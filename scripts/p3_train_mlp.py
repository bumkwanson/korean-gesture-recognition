
from pathlib import Path
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# 실험 8: 시간축을 유지하는 모델 (1D-CNN)
# MLP는 Flatten에서 시간축이 사라져 프레임 순서를 못 본다.
# 1D-CNN은 (B, 30, F)를 (B, F, 30)으로 바꿔 시간축을 따라 같은 필터(5프레임 = 약 0.17초)를 밀며
# 짧은 움직임 패턴을 찾고, 마지막에 시간축 평균으로 합친다. 같은 필터를 재사용해서 파라미터도 MLP보다 훨씬 적다.
class ActionCNN1D(nn.Module):
    def __init__(self, in_features=99, num_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, 64, kernel_size=5, padding=2),   # (B, 64, 30) 시간축 유지
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),            # (B, 64, 30) 시간축 유지
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),                                # (B, 64, 1) 시간축을 평균으로 축소
        )
        self.fc = nn.Linear(64, num_classes)                        # (B, 5)

    def forward(self, x):                   # x: (B, 30, F)
        x = x.transpose(1, 2)              # (B, F, 30)
        return self.fc(self.conv(x).squeeze(-1))


# 실험 12·13: 순환 모델 (GRU / LSTM)
# 프레임을 순서대로 하나씩 읽으며 상태(hidden)를 갱신하고, 마지막 상태로 분류한다.
# 1D-CNN(짧은 구간 패턴)과 달리 윈도우 전체의 순서를 기억할 수 있다.
class ActionRNN(nn.Module):
    def __init__(self, in_features=99, num_classes=5, cell="gru", hidden=64):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(in_features, hidden, num_layers=1, batch_first=True)   # (B, T, F) -> (B, T, 64)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):                   # x: (B, T, F)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])          # 마지막 프레임의 상태 -> (B, 5)


def build_model(model_type, seq_len, n_features, num_classes):
    if model_type == "cnn1d":
        return ActionCNN1D(in_features=n_features, num_classes=num_classes)
    if model_type in ("gru", "lstm"):
        return ActionRNN(in_features=n_features, num_classes=num_classes, cell=model_type)
    return ActionMLP(input_size=seq_len * n_features, num_classes=num_classes)


def main():
    train_seed = int(os.environ.get("TRAIN_SEED", 42))
    torch.manual_seed(train_seed)
    np.random.seed(train_seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    log = []
    def say(msg):
        print(msg)
        log.append(msg)

    say(f"Device: {device}")

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # 입력 크기는 데이터에서 읽음 (속도 특징을 넣으면 30*99 -> 30*198)
    input_size = X_train.shape[1] * X_train.shape[2]
    say(f"Input shape: {X_train.shape[1:]} -> input_size {input_size}")
    import json as _json
    _cfg_path = DATA_DIR / "config.json"
    model_type = _json.load(open(_cfg_path, encoding="utf-8")).get("model_type", "mlp") if _cfg_path.exists() else "mlp"
    model = build_model(model_type, X_train.shape[1], X_train.shape[2], 5).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    say(f"Model: {model_type}, parameters: {n_params}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        say(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    say(f"Best validation accuracy: {best_val_acc:.3f}")

    # 혼동 행렬 저장 (best 모델, val 데이터 기준)
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, v in sorted(labels.items(), key=lambda x: x[1])]

    model.load_state_dict(torch.load(MODEL_DIR / "best_mlp.pth", weights_only=True))
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_val, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for t_, p_ in zip(y_val, y_pred):
        cm[t_, p_] += 1
    say("\nConfusion matrix (rows = true, cols = pred):")
    say(str(class_names))
    say(str(cm))

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), class_names, rotation=45)
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    # 실험 이름으로 저장 (덮어쓰기 방지)
    config_path = DATA_DIR / "config.json"
    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    run = config.get("run_name", "run")
    i = 1
    while (results_dir / f"cm_{run}.png").exists():
        i += 1
        run = f"{config.get('run_name', 'run')}_{i}"

    ax.set_title(f"{run}  (best val acc {best_val_acc:.3f})")
    plt.savefig(results_dir / f"cm_{run}.png", bbox_inches="tight")
    with open(results_dir / f"log_{run}.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(config, indent=2, ensure_ascii=False) + "\n\n")
        f.write("\n".join(log))
    print("Saved:", results_dir / f"cm_{run}.png", "/", results_dir / f"log_{run}.txt")

    # 실험 비교용 요약 (run_compare.py)
    summary = results_dir / "summary_val.csv"
    new = not summary.exists()
    with open(summary, "a", encoding="utf-8") as f:
        if new:
            f.write("run,train_seed,best_val_acc," + ",".join(f"val_{c}" for c in class_names) + "\n")
        per_class = [f"{cm[i, i]}/{cm[i].sum()}" for i in range(n)]
        f.write(f"{run},{train_seed},{best_val_acc:.4f}," + ",".join(per_class) + "\n")


if __name__ == "__main__":
    main()
