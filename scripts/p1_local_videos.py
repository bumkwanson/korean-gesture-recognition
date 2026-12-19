# 직접 촬영한 영상(로컬 파일)에서 3D 키포인트 추출
# videos/train/<class>/*.mp4 -> raw_keypoints/<class>/*.npz   (학습 + 검증)
# videos/test/<class>/*.mp4  -> test_keypoints/<class>/*.npz  (테스트, 학습에 절대 안 씀)
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from p1_create_raw_keypoints import extract_3d_keypoints

ROOT = Path(__file__).resolve().parent.parent
JOBS = [
    (ROOT / "data" / "videos" / "train", ROOT / "data" / "raw_keypoints"),
    (ROOT / "data" / "videos" / "test", ROOT / "data" / "test_keypoints"),
    # 추가 테스트: 또 다른 사람, 정면 카메라 (각도가 바뀌면 성능이 얼마나 떨어지는지)
    (ROOT / "data" / "videos" / "test_front", ROOT / "data" / "test_front_keypoints"),
]

for video_dir, out_dir in JOBS:
    if not video_dir.exists():
        continue
    for class_dir in sorted(p for p in video_dir.iterdir() if p.is_dir()):
        out = out_dir / class_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for video in sorted(class_dir.iterdir()):
            if video.suffix.lower() not in (".mp4", ".mov"):
                continue
            if (out / f"{video.stem}.npz").exists():
                print(f"[skip] {video.name} (이미 추출됨)")
                continue
            print(f"[{video_dir.name}/{class_dir.name}] {video.name}")
            extract_3d_keypoints(str(video), str(out), video.stem)
