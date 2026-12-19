import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def fix_spikes(seq, threshold=0.1):
    """
    seq: (T,33,3)
    한 프레임만 튀었다가 돌아오는 값을 찾아서 앞뒤 프레임으로 보간
    threshold: 한 프레임에 이 거리(m) 이상 움직이면 '크게 움직임'
    """
    out = seq.copy()
    move = np.linalg.norm(np.diff(seq, axis=0), axis=2)   # (T-1,33) 프레임 간 이동 거리

    # t-1→t 크게 움직이고, t→t+1도 크게 움직이면 t는 튄 값
    spike = np.zeros(seq.shape[:2], dtype=bool)
    spike[1:-1] = (move[:-1] > threshold) & (move[1:] > threshold)
    print(f"spikes fixed: {spike.sum()}")

    t = np.arange(len(seq))
    for j in range(33):
        bad = spike[:, j]
        if bad.any():
            for k in range(3):
                out[bad, j, k] = np.interp(t[bad], t[~bad], seq[~bad, j, k])
    return out

def moving_average(seq, window=5):
    """
    seq: (T,33,3)
    각 프레임을 앞뒤 (window//2) 프레임과 평균내서 떨림을 줄임
    window: 평균낼 프레임 수 (홀수). 클수록 더 부드러워짐
    """

    half = window // 2
    # 맨 앞/뒤 프레임도 평균낼 수 있도록 양 끝 프레임을 복사해서 붙임
    padded = np.pad(seq, ((half, half), (0, 0), (0, 0)), mode="edge")

    out = np.zeros_like(seq)
    for t in range(len(seq)):
        out[t] = padded[t : t + window].mean(axis=0)  # t를 중심으로 window개 평균
    return out

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # 3) My post-processing: spike interpolation → moving average
        refined_seq = fix_spikes(target_seq)
        refined_seq = moving_average(refined_seq, window=15)
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        export_unity_csv(refined_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))

    print("\nDone processing all keypoint files.")

    base = "Golf_Swing_Slow_Motion"
    target = np.load(os.path.join(OUT_DIR, f"{base}_target.npy"))
    refined = np.load(os.path.join(OUT_DIR, f"{base}_refined.npy"))

    import matplotlib.pyplot as plt
    t = np.arange(len(target)) / 30          # 프레임 번호 → 초

    # 그래프 1: smoothing만 vs 보간+smoothing
    plt.figure(figsize=(10, 3))
    plt.plot(t, target[:, 15, 1], label="baseline (p1_2)")
    plt.plot(t, moving_average(target, window=15)[:, 15, 1], label="smoothing only")
    plt.plot(t, refined[:, 15, 1], label="spike fix + smoothing")
    plt.xlabel("time (s)"); plt.ylabel("left wrist height (m)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "wrist_compare.png"))
    plt.show()

    # 그래프 2: window 크기 비교 (5 / 15 / 31)
    plt.figure(figsize=(10, 3))
    plt.plot(t, target[:, 15, 1], label="baseline (p1_2)")
    for w in [5, 15, 31]:
        plt.plot(t, moving_average(target, window=w)[:, 15, 1], label=f"window={w}")
    plt.xlabel("time (s)"); plt.ylabel("left wrist height (m)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "window_compare.png"))
    plt.show()

    # IF you want to visualize the output
    vis = PoseViser(fps=60)
    vis.play_two_sequences(target, refined)

if __name__ == "__main__":
    main()