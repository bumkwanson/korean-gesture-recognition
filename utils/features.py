import numpy as np


def normalize_facing(motion):
    """
    몸이 바라보는 방향(yaw)을 하나로 맞춘다.
    motion: (T, 33, 3)  ->  (T, 33, 3)

    왼쪽 어깨(11) - 오른쪽 어깨(12) 벡터의 영상 평균 방향을 구하고,
    y축(세로축) 기준으로 회전시켜 이 벡터가 x축과 나란하게 만든다.
    영상 전체에 같은 각도를 적용해서, 고개 젓기 같은 회전 동작은 그대로 남긴다.
    """
    shoulder = motion[:, 11] - motion[:, 12]
    mean_vec = shoulder.mean(axis=0)
    yaw = np.arctan2(mean_vec[2], mean_vec[0])

    c, s = np.cos(yaw), np.sin(yaw)
    rot_y = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c],
    ])
    return motion @ rot_y.T


# MediaPipe 33관절의 왼쪽 <-> 오른쪽 짝
_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
             (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
             (27, 28), (29, 30), (31, 32)]
_MIRROR_IDX = list(range(33))
for a, b in _LR_PAIRS:
    _MIRROR_IDX[a], _MIRROR_IDX[b] = b, a


def mirror(motion):
    """
    좌우 반전: x 좌표를 뒤집고 왼쪽/오른쪽 관절 번호를 바꾼다.
    왼손으로 흔든 영상 -> 오른손으로 흔든 영상이 된다.
    motion: (T, 33, 3) -> (T, 33, 3)
    """
    out = motion[:, _MIRROR_IDX].copy()
    out[..., 0] *= -1
    return out


def add_velocity(seq, fps=30):
    """
    위치 + 속도(프레임 간 차이)를 이어 붙인다.
    seq: (SEQ_LENGTH, 99) -> (SEQ_LENGTH, 198)
    첫 프레임의 속도는 0으로 둔다.
    프레임 간 차이에 FPS(30)를 곱해 m/s 단위로 만든다.
    (그대로 두면 값이 위치보다 100배 정도 작아서 모델이 무시하기 쉬움)
    """
    vel = np.diff(seq, axis=0, prepend=seq[:1]) * fps
    return np.concatenate([seq, vel], axis=1)


def add_head_relative(seq):
    """
    실험 9: 어깨 기준 머리 상대 좌표를 붙인다.
    seq: (SEQ_LENGTH, 99) -> (SEQ_LENGTH, 99 + 33)

    머리 점 11개(코·눈·귀·입, 0~10번)에서 어깨 중심(11, 12번의 가운데)을 빼고
    어깨 너비로 나눈다. 몸이 흔들리거나 체형이 달라도 '목 위에서 머리가 어떻게 움직였는지'만 남는다.
    (실패 분석: 끄덕이기/고개 젓기의 차이는 머리의 2~8cm 움직임인데, 99개 좌표 안에서 몸 전체 움직임에 묻혔다)
    """
    m = seq.reshape(len(seq), 33, 3)
    center = (m[:, 11] + m[:, 12]) / 2
    width = np.linalg.norm(m[:, 11] - m[:, 12], axis=1, keepdims=True) + 1e-6
    head = (m[:, :11] - center[:, None]) / width[:, None]
    return np.concatenate([seq, head.reshape(len(seq), 33)], axis=1)
