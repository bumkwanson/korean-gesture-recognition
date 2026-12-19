
from pathlib import Path
import json
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.features import normalize_facing, mirror, add_velocity, add_head_relative
sys.path.append(str(Path(__file__).resolve().parent))
from p1_2_post_processing import fix_spikes, moving_average   # 과제 3에서 만든 후처리

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = int(os.environ.get("SEQ_LENGTH", 60))   # 실험 10: 30(1초) -> 60(2초). 최종 모델은 60
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

# 실험 이름: 결과 파일(results/)에 이 이름이 붙는다.
# 아래 기본값 = 최종 모델(E12): 방향 정규화 + 좌우 반전 + 후처리 + 머리 상대 좌표 + 2초 윈도우 + GRU.
# 다른 설정은 run_compare.py가 환경변수로 바꿔서 실행한다.
RUN_NAME = "final_E12"

# 실험 2: 몸 방향(yaw) 정규화 사용 여부
NORMALIZE_FACING = True

# 실험 3: 학습 데이터에 좌우 반전 영상 추가 (train에만 적용)
AUGMENT_MIRROR = True

# 실험 4: 위치에 속도(프레임 간 차이) 특징 추가
USE_VELOCITY = False

# 실험 5: 과제 3 후처리 (튐 보간 + 이동평균)
# window: 과제 3(골프 슬로모션)은 15였지만, 끄덕이기 한 번이 약 0.5초(15프레임)라
# 15로 하면 끄덕임 크기가 약 30% 줄어듦 -> 5 사용
POSTPROCESS = True
SMOOTH_WINDOW = 5

# run_compare.py에서 실험 설정을 바꿀 때 쓰는 환경변수 (없으면 위 값 그대로)
def _flag(name, default):
    v = os.environ.get(name)
    return default if v is None else v == "1"

RUN_NAME = os.environ.get("RUN_NAME", RUN_NAME)
NORMALIZE_FACING = _flag("NORMALIZE_FACING", NORMALIZE_FACING)
AUGMENT_MIRROR = _flag("AUGMENT_MIRROR", AUGMENT_MIRROR)
USE_VELOCITY = _flag("USE_VELOCITY", USE_VELOCITY)
POSTPROCESS = _flag("POSTPROCESS", POSTPROCESS)

# 실험 7: 친구B(원래 테스트) 영상도 학습에 넣기 -> 학습 3명. 이때 평가는 정면 테스트(다른 사람)로만 한다.
ADD_FRIEND_TO_TRAIN = _flag("ADD_FRIEND_TO_TRAIN", False)
FRIEND_DIR = ROOT / "data" / "test_keypoints"

# 실험 8·12·13: 모델 종류 (mlp = 베이스라인, cnn1d = 1D-CNN, gru, lstm). p3, p4가 config.json에서 읽는다.
MODEL_TYPE = os.environ.get("MODEL_TYPE", "gru")   # 최종 모델(E12) = GRU

# 실험 9: 어깨 기준 머리 상대 좌표 추가 (실패 분석에서 나온 해결책)
USE_HEAD_REL = _flag("USE_HEAD_REL", True)   # 최종 모델은 사용

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))
        if ADD_FRIEND_TO_TRAIN:
            paths += sorted((FRIEND_DIR / class_dir.name).glob("*.npz"))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)

                if POSTPROCESS:
                    motion = fix_spikes(motion)
                    motion = moving_average(motion, window=SMOOTH_WINDOW)

                if NORMALIZE_FACING:
                    motion = normalize_facing(motion)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion)
                if USE_VELOCITY:
                    sequences = [add_velocity(s) for s in sequences]
                if USE_HEAD_REL:
                    sequences = [add_head_relative(s) for s in sequences]

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))

                    if AUGMENT_MIRROR:
                        mirrored = mirror(motion)
                        if NORMALIZE_FACING:
                            mirrored = normalize_facing(mirrored)
                        mirrored_seqs = create_sequences(mirrored)
                        if USE_VELOCITY:
                            mirrored_seqs = [add_velocity(s) for s in mirrored_seqs]
                        if USE_HEAD_REL:
                            mirrored_seqs = [add_head_relative(s) for s in mirrored_seqs]
                        X_train.extend(mirrored_seqs)
                        y_train.extend([label] * len(mirrored_seqs))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    config = {
        "run_name": RUN_NAME,
        "normalize_facing": NORMALIZE_FACING,
        "augment_mirror": AUGMENT_MIRROR,
        "use_velocity": USE_VELOCITY,
        "postprocess": POSTPROCESS,
        "add_friend_to_train": ADD_FRIEND_TO_TRAIN,
        "model_type": MODEL_TYPE,
        "use_head_rel": USE_HEAD_REL,
        "smooth_window": SMOOTH_WINDOW,
        "seq_length": SEQ_LENGTH,
        "stride": STRIDE,
        "seed": SEED,
        "X_train": list(X_train.shape),
        "X_val": list(X_val.shape),
    }
    with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
