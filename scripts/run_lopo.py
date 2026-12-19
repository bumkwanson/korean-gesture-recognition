# 사람 단위 교차 검증 (Leave-One-Person-Out)
# 4명(여자친구 gf, 본인 me, 친구 fr, 정면 친구 fr2) 중 한 명을 빼고 나머지로 학습 -> 뺀 사람으로 테스트.
# "결론이 테스트 친구 한 명에게만 맞는 것 아닌가?"를 확인하기 위한 실험.
# - 비교: D(최종 전처리) vs E9(D + 머리 상대 좌표), 학습 seed 1, 2, 42
# - 검증 데이터로 고르지 않고 30 epoch 마지막 모델을 그대로 평가 (테스트 사람을 고르는 데 쓰지 않기 위해)
# 실행: python scripts/run_lopo.py   -> results/summary_lopo.csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.append(str(SCRIPT_DIR))
sys.path.append(str(ROOT))
from p3_train_mlp import build_model, BATCH_SIZE, EPOCHS, LEARNING_RATE
from p4_predict import load_raw_keypoints, create_sequences
from p1_2_post_processing import fix_spikes, moving_average
from utils.features import normalize_facing, mirror, add_head_relative

CLASSES = ["deep_bow", "light_bow", "nod", "shake", "wave"]
DIRS = [ROOT / "data" / "raw_keypoints", ROOT / "data" / "test_keypoints", ROOT / "data" / "test_front_keypoints"]
PEOPLE = {"gf": "여자친구", "me": "본인", "fr": "친구", "fr2": "정면 친구"}
CONFIGS = {"D_final": False, "E9_head": True}   # 머리 상대 좌표 사용 여부
SEEDS = [1, 2, 42]


def person_of(stem):
    for key in ["fr2", "gf", "me", "fr"]:          # fr2를 fr보다 먼저 확인
        if f"_{key}_" in stem + "_":
            return key
    raise ValueError(stem)


def windows(motion, head):
    seqs = create_sequences(motion)
    if head:
        seqs = [add_head_relative(s) for s in seqs]
    return np.asarray(seqs, dtype=np.float32)


# 영상별 전처리 결과를 한 번만 만들어 둔다
videos = []   # (person, label, motion)
for d in DIRS:
    for li, c in enumerate(CLASSES):
        for p in sorted((d / c).glob("*.npz")):
            m = load_raw_keypoints(p)
            m = moving_average(fix_spikes(m), window=5)
            videos.append((person_of(p.stem), li, normalize_facing(m), normalize_facing(mirror(m)), p.stem))
print("videos per person:", {k: sum(v[0] == k for v in videos) for k in PEOPLE})

rows = []
for cfg, head in CONFIGS.items():
    for out in PEOPLE:
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            X, y = [], []
            for person, li, m, mm, _ in videos:
                if person == out:
                    continue
                for mot in (m, mm):                  # 원본 + 좌우 반전 (train만)
                    w = windows(mot, head); X.append(w); y += [li] * len(w)
            X = torch.tensor(np.concatenate(X)); y = torch.tensor(y)
            model = build_model("mlp", X.shape[1], X.shape[2], 5)
            opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            loss_fn = nn.CrossEntropyLoss()
            for _ in range(EPOCHS):
                model.train()
                for xb, yb in DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True):
                    opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
            model.eval()
            win_ok = win_n = vid_ok = vid_n = 0
            per = {c: [0, 0] for c in CLASSES}
            for person, li, m, _, stem in videos:
                if person != out:
                    continue
                with torch.no_grad():
                    prob = torch.softmax(model(torch.tensor(windows(m, head))), dim=1).numpy()
                pred = prob.argmax(1)
                win_ok += (pred == li).sum(); win_n += len(pred)
                per[CLASSES[li]][0] += (pred == li).sum(); per[CLASSES[li]][1] += len(pred)
                vid_ok += int(prob.mean(0).argmax() == li); vid_n += 1
            r = [cfg, out, seed, win_ok / win_n, vid_ok, vid_n] + [f"{a}/{b}" for a, b in per.values()]
            rows.append(r)
            print(f"{cfg:8s} test={PEOPLE[out]:5s} seed={seed:2d}  window {win_ok / win_n:.3f}  video {vid_ok}/{vid_n}  "
                  + " ".join(f"{c}:{a}/{b}" for c, (a, b) in per.items()), flush=True)

out_path = ROOT / "results" / "summary_lopo.csv"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("config,test_person,seed,window_acc,video_ok,video_n," + ",".join(CLASSES) + "\n")
    for r in rows:
        f.write(",".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in r) + "\n")

print("\n=== 평균 (seed 3개) ===")
for cfg in CONFIGS:
    for out in PEOPLE:
        a = [r[3] for r in rows if r[0] == cfg and r[1] == out]
        v = [r[4] / r[5] for r in rows if r[0] == cfg and r[1] == out]
        print(f"{cfg:8s} test={PEOPLE[out]:5s}  window {np.mean(a) * 100:.1f} ± {np.std(a) * 100:.1f}  video {np.mean(v) * 100:.0f}%")
print("저장:", out_path)
