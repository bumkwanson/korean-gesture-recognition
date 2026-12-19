# 한국식 인사·반응 제스처 인식 (Final Project)

인공지능과머신러닝 02분반 / 20221169 손범관

MediaPipe 3D 키포인트로 5가지 동작을 분류합니다. 기존 베이스라인 MLP에서 시작해 입력과 데이터 처리를 실험으로 고쳤고, 마지막에 그 입력 위에서 MLP·1D-CNN·GRU·LSTM을 비교해 GRU를 최종 모델로 골랐습니다.

| 클래스    | 폴더        | 정답 기준                                     |
| --------- | ----------- | --------------------------------------------- |
| 끄덕이기  | `nod`       | 몸 고정, 고개만 위아래 반복                   |
| 고개 젓기 | `shake`     | 몸 고정, 고개만 좌우 반복                     |
| 목례      | `light_bow` | 상체를 15~20° 살짝 숙였다 올리기              |
| 깊은 인사 | `deep_bow`  | 상체를 45° 이상 숙였다 올리기                 |
| 손 흔들기 | `wave`      | 손을 얼굴 높이로 들고 좌우 반복 (어느 손이든) |

## 1. 환경 설치

Python 3.10

```bash
pip install -r requirements.txt
```

conda를 쓰면: `conda env create -f environment.yml` → `conda activate ai_ml_final` → `pip install torch` (GPU는 pytorch.org 에서 CUDA 버전에 맞게 설치)

## 2. 최종 모델 재현 (레포의 키포인트로 바로 실행)

원본 영상은 올리지 않았습니다. 대신 추출한 키포인트(`.npz`)가 들어 있어서 **p2부터** 바로 실행할 수 있습니다. 모든 경로는 `final_project/` 기준 상대 경로입니다.

```bash
cd final_project
python scripts/p2_create_dataset.py   # 전처리 + 2초(60프레임) 윈도우 -> data/dataset/
python scripts/p3_train_mlp.py        # 학습 -> checkpoints/best_mlp.pth (파일 이름은 그대로, 내용은 GRU), results/cm_final_E12.png, log
python scripts/p4_eval_test.py        # 테스트(학습에 없는 친구B) -> results/cm_test_final_E12.png, timeline json
set TEST_SET=front                    # (macOS/Linux: export TEST_SET=front)
python scripts/p4_eval_test.py        # 정면 테스트(친구C, 정면 카메라)
python scripts/p4_predict.py          # 영상 1개 예측 + viser 3D 시각화 (INPUT_PATH 수정)
```

`p2_create_dataset.py`의 기본값이 최종 모델(E12)입니다: 몸 방향 정규화 + 좌우 반전(train만) + 과제 3 후처리 + 어깨 기준 머리 상대 좌표 + 2초 윈도우 + GRU. 기대 결과(학습 seed 42): 친구B 테스트 윈도우 89.6%, 영상 10/10.

### 데모 실행 방법

```bash
python scripts/p4_eval_test.py   # 테스트 영상 10개의 예측·확신도 출력, 윈도우별 예측을 results/timeline_test_final_E12.json 에 저장
python scripts/p4_predict.py     # 영상 1개(INPUT_PATH)의 클래스별 확률 출력 + viser 3D 시각화
```

재실행 순서: (`p1_local_videos` →) `p1_2_post_processing`(p2가 불러 씀) → `p2_create_dataset` → `p3_train_mlp` → `p4_eval_test` / `p4_predict`

## 3. 비교 실험 재현

```bash
python scripts/run_compare.py    # A~D, E7~E13 × 학습 seed 3개 -> results/summary_val.csv, summary_test.csv, summary_test_front.csv
set ONLY=E12                     # 일부만 돌릴 때 (이름이 ONLY로 시작하는 설정만)
python scripts/run_lopo.py       # 사람 단위 교차 검증 (4명 중 1명씩 빼고 테스트) -> results/summary_lopo.csv
```

`run_compare.py`는 마지막에 실행한 설정의 seed 42 모델을 `checkpoints/best_mlp.pth`에 남깁니다. 끝난 뒤 `set ONLY=E12`로 한 번 더 실행하면 최종 모델로 돌아옵니다.

### 영상부터 다시 만들 때

```text
p1_local_videos.py  (data/videos/train, test, test_front 의 영상 -> raw_keypoints, test_keypoints, test_front_keypoints)
  -> p2_create_dataset.py  (과제 3 후처리 p1_2_post_processing 의 fix_spikes, moving_average 를 불러 씀)
  -> p3_train_mlp.py
  -> p4_eval_test.py
```

휴대폰 영상은 회전 정보가 무시될 수 있으니 ffmpeg로 회전을 적용하고 30fps로 맞춰서 넣습니다.

## 4. 결과 요약

데이터: 학습·검증 = 친구A 2세션 + 본인 2세션 (클래스당 4개 영상, train 3 / val 1, 영상 단위 분할). 테스트 = 학습에 없는 친구B 2세션(10개 영상) + 친구C 정면 1세션(5개 영상).

같은 최종 데이터, 학습 seed 1·2·42 평균 (윈도우 정확도):

| 설정    | 바꾼 것                          | val       | 친구B 테스트 | 정면 테스트 |
| ------- | -------------------------------- | --------- | ------------ | ----------- |
| A       | 베이스라인 (원본 좌표)           | 61.1%     | 53.7%        | 58.4%       |
| B       | + 몸 방향 정규화                 | 60.7%     | 48.7%        | 46.5%       |
| C       | + 좌우 반전                      | 57.2%     | 55.6%        | 61.4%       |
| D       | + 과제 3 후처리 (평가 당시 최종) | 58.1%     | 49.0%        | 52.0%       |
| E9      | + 어깨 기준 머리 상대 좌표       | 71.4%     | 70.6%        | 69.4%       |
| E10     | + 윈도우 2초                     | 77.5%     | 82.5%        | 69.8%       |
| **E12** | **모델만 GRU (최종)**            | **78.2%** | **89.5%**    | **82.7%**   |
| E13     | 모델만 LSTM                      | 75.4%     | 81.7%        | 75.6%       |

- 가장 헷갈린 쌍은 끄덕이기 ↔ 고개 젓기. 실패 분석에서 "머리 움직임이 몸 전체 좌표에 묻힌다"를 찾아 머리 상대 좌표(E9)를 넣었고, "1초 윈도우가 인사 동작의 일부만 본다"를 찾아 2초 윈도우(E10)를 넣었습니다.
- 사람 단위 교차 검증: 4명 모두에서 E9가 D보다 높았습니다 (평균 54.3% → 74.4%).
- 입력을 고친 뒤 순서를 읽는 GRU가 남은 끄덕이기↔고개 젓기 혼동까지 풀었습니다 (원본 입력의 1D-CNN(E8)은 못 풀었음).
- 남은 실패: 친구C(정면 카메라)의 깊은 인사가 목례로 예측됨.
- E1~E6(평가 전 1회 실행 실험), E7·E8·E11·E13과 자세한 분석은 보고서(PDF)에 있습니다.

## 폴더 구성

```text
final_project/
├─ README.md, requirements.txt, environment.yml
├─ scripts/
│  ├─ p1_create_raw_keypoints.py, p1_local_videos.py   키포인트 추출
│  ├─ p1_2_post_processing.py                          과제 3 후처리
│  ├─ p2_create_dataset.py                             전처리·윈도우 (실험 옵션)
│  ├─ p3_train_mlp.py                                  학습 (MLP, 1D-CNN, GRU, LSTM)
│  ├─ p4_predict.py, p4_eval_test.py                   예측·테스트 평가
│  └─ run_compare.py, run_lopo.py                      비교 실험, 사람 단위 교차 검증
├─ utils/features.py   몸 방향 정규화, 좌우 반전, 속도, 머리 상대 좌표
├─ data/raw_keypoints/<class>/*.npz          학습·검증 키포인트
├─ data/test_keypoints/<class>/*.npz         테스트 키포인트 (친구B)
├─ data/test_front_keypoints/<class>/*.npz   정면 테스트 키포인트 (친구C)
├─ checkpoints/best_mlp.pth                  최종 모델 (E12 GRU, seed 42)
└─ results/   혼동 행렬, 학습 로그, summary csv, experiments.md
```
