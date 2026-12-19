# 테스트 폴더 전체 평가 (학습·검증에 쓰지 않은 test_keypoints/<class>/*.npz)
# - p2에서 쓴 전처리(config.json)를 그대로 적용
# - 윈도우(30프레임) 단위 정확도 + 영상 단위 정확도(윈도우 확률 평균, 교수님 p4 방식)
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.append(str(SCRIPT_DIR))
sys.path.append(str(ROOT))

from p3_train_mlp import build_model
import p4_predict
from p4_predict import load_raw_keypoints, create_sequences
from p1_2_post_processing import fix_spikes, moving_average
from utils.features import normalize_facing, add_velocity, add_head_relative

# TEST_SET=front 이면 정면 테스트(다른 사람, 정면 카메라)를 평가
TEST_SET = os.environ.get("TEST_SET", "test")
TEST_DIR = ROOT / "data" / ("test_front_keypoints" if TEST_SET == "front" else "test_keypoints")
TAG = "test_front" if TEST_SET == "front" else "test"
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
RESULTS_DIR = ROOT / "results"


def plot_cm(cm, names, title, path):
    n = len(names)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(n), names, rotation=45)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    with open(DATA_DIR / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    names = [k for k, v in sorted(labels.items(), key=lambda x: x[1])]
    n = len(names)
    p4_predict.SEQ_LENGTH = config.get("seq_length", 30)   # 학습과 같은 윈도우 길이 (실험 10)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
    input_size = X_train.shape[1] * X_train.shape[2]
    model = build_model(config.get("model_type", "mlp"), X_train.shape[1], X_train.shape[2], n).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    log = []
    def say(msg):
        print(msg)
        log.append(msg)

    cm_win = np.zeros((n, n), dtype=int)
    timeline = {}   # 데모 영상용: 영상별 윈도우 예측 기록
    cm_vid = np.zeros((n, n), dtype=int)

    for class_name in names:
        for path in sorted((TEST_DIR / class_name).glob("*.npz")):
            motion = load_raw_keypoints(path)
            if config.get("postprocess"):
                motion = fix_spikes(motion)
                motion = moving_average(motion, window=config.get("smooth_window", 5))
            if config.get("normalize_facing"):
                motion = normalize_facing(motion)
            seqs = create_sequences(motion)
            if config.get("use_velocity"):
                seqs = np.asarray([add_velocity(s) for s in seqs], dtype=np.float32)
            if config.get("use_head_rel"):
                seqs = np.asarray([add_head_relative(s) for s in seqs], dtype=np.float32)

            with torch.no_grad():
                prob = torch.softmax(model(torch.from_numpy(seqs).float().to(device)), dim=1).cpu().numpy()

            true = labels[class_name]
            timeline[path.stem] = {
                "true": class_name,
                "seq_length": config.get("seq_length", 30),
                "stride": 15,
                "windows": [
                    {"start_frame": i * 15, "pred": names[int(p.argmax())], "conf": float(p.max())}
                    for i, p in enumerate(prob)
                ],
            }
            for p in prob.argmax(1):
                cm_win[true, p] += 1
            avg = prob.mean(0)
            pred = int(avg.argmax())
            cm_vid[true, pred] += 1
            mark = "O" if pred == true else "X"
            say(f"[{mark}] {path.name:28s} true={class_name:9s} pred={names[pred]:9s} "
                f"conf={avg[pred]:.2f}  windows correct {int((prob.argmax(1) == true).sum())}/{len(prob)}")

    win_acc = np.trace(cm_win) / cm_win.sum()
    vid_acc = np.trace(cm_vid) / cm_vid.sum()
    say(f"\nTest window accuracy: {win_acc:.3f}  ({np.trace(cm_win)}/{cm_win.sum()})")
    say(f"Test video accuracy:  {vid_acc:.3f}  ({np.trace(cm_vid)}/{cm_vid.sum()})")
    say("\nWindow confusion matrix (rows = true, cols = pred):")
    say(str(names))
    say(str(cm_win))

    RESULTS_DIR.mkdir(exist_ok=True)
    run = config.get("run_name", "run")
    plot_cm(cm_win, names, f"{TAG.upper()} {run} (window acc {win_acc:.3f})", RESULTS_DIR / f"cm_{TAG}_{run}.png")
    with open(RESULTS_DIR / f"timeline_{TAG}_{run}.json", "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=1, ensure_ascii=False)
    with open(RESULTS_DIR / f"log_{TAG}_{run}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("Saved:", RESULTS_DIR / f"cm_{TAG}_{run}.png")

    # 실험 비교용 요약 (run_compare.py)
    summary = RESULTS_DIR / f"summary_{TAG}.csv"
    new = not summary.exists()
    with open(summary, "a", encoding="utf-8") as f:
        if new:
            f.write("run,test_window_acc,test_video_acc," + ",".join(f"test_{c}" for c in names) + "\n")
        per_class = [f"{cm_win[i, i]}/{cm_win[i].sum()}" for i in range(n)]
        f.write(f"{run},{win_acc:.4f},{vid_acc:.4f}," + ",".join(per_class) + "\n")


if __name__ == "__main__":
    main()
