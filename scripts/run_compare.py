# 최종 데이터(학습 2명, 테스트 1명)에서 베이스라인 -> 최종 모델까지 단계별 비교
# 설정 4개 x 학습 seed 3개를 차례로 실행하고, results/summary_val.csv, summary_test.csv에 쌓는다.
# 실행: python scripts/run_compare.py
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

CONFIGS = [
    # 이름,            방향 정규화, 좌우 반전, 후처리
    ("A_baseline",      "0", "0", "0"),
    ("B_facing",        "1", "0", "0"),
    ("C_facing_mirror", "1", "1", "0"),
    ("D_final",         "1", "1", "1"),
    ("E7_friend_train", "1", "1", "1"),   # D + 친구B 영상을 학습에 추가 (학습 3명), 정면 테스트만 의미 있음
    ("E8_cnn1d",        "1", "1", "1"),   # D와 같은 데이터·전처리, 모델만 1D-CNN (시간축 유지)
    ("E9_head_mlp",     "1", "1", "1"),   # D + 어깨 기준 머리 상대 좌표
    ("E9_head_cnn1d",   "1", "1", "1"),   # E8 + 어깨 기준 머리 상대 좌표
    ("E10_win2s",       "1", "1", "1"),   # E9 + 윈도우 1초 -> 2초 (깊은 인사 실패 분석에서 나온 해결책)
    ("E11_head_only",   "0", "0", "0"),   # A(원본) + 머리 상대 좌표만: 머리 좌표 하나의 효과
    ("E12_gru",         "1", "1", "1"),   # E10과 같은 입력, 모델만 GRU
    ("E13_lstm",        "1", "1", "1"),   # E10과 같은 입력, 모델만 LSTM
]
SEEDS = [1, 2, 42]   # 42를 마지막에: 끝나면 체크포인트가 최종 모델(seed 42)로 남음

# E7을 먼저 돌리고 D_final을 마지막에 -> 끝나면 체크포인트가 최종 모델(D, seed 42)로 남음
CONFIGS = [c for c in CONFIGS if c[0][0] == "E"] + [c for c in CONFIGS if c[0][0] != "E"]

# 일부만 돌릴 때: set ONLY=E9  (이름이 ONLY로 시작하는 설정만 실행)
ONLY = os.environ.get("ONLY")
if ONLY:
    CONFIGS = [c for c in CONFIGS if c[0].startswith(ONLY)]

for name, facing, mirror, post in CONFIGS:
    for seed in SEEDS:
        env = dict(os.environ)
        env.update({
            "RUN_NAME": f"cmp_{name}_seed{seed}",
            "NORMALIZE_FACING": facing,
            "AUGMENT_MIRROR": mirror,
            "USE_VELOCITY": "0",
            "POSTPROCESS": post,
            "TRAIN_SEED": str(seed),
            "ADD_FRIEND_TO_TRAIN": "1" if name.startswith("E7") else "0",
            "MODEL_TYPE": "cnn1d" if ("cnn1d" in name) else "gru" if name.startswith("E12") else "lstm" if name.startswith("E13") else "mlp",
            "USE_HEAD_REL": "1" if name.startswith(("E9", "E10", "E11", "E12", "E13")) else "0",
            "SEQ_LENGTH": "60" if name.startswith(("E10", "E12", "E13")) else "30",
        })
        print(f"\n===== {name} / seed {seed} =====", flush=True)
        scripts = ["p2_create_dataset.py", "p3_train_mlp.py"]
        if not name.startswith("E7"):          # E7은 친구B가 학습에 들어가서 친구B 테스트는 하지 않음
            scripts.append("p4_eval_test.py")
        for script in scripts:
            subprocess.run([sys.executable, str(SCRIPTS / script)], env=env, check=True)
        # 같은 모델로 정면 테스트(다른 사람)도 평가
        subprocess.run([sys.executable, str(SCRIPTS / "p4_eval_test.py")], env={**env, "TEST_SET": "front"}, check=True)

print("\n끝. results/summary_val.csv, summary_test.csv, summary_test_front.csv 를 확인하세요.")
