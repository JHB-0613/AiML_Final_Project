import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.signal import savgol_filter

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

TARGET_FPS = 30
NORMALIZE = True      # 어깨 기준 정규화 (Exp01부터 사용)


def resample_fps(seq, frames, fps, target_fps=TARGET_FPS):
    """seq: (T,33,3), frames: 실제 프레임 번호 (T,) → 30fps로 다시 뽑은 (T',33,3)"""
    t_src = frames / fps                                         # 각 프레임의 실제 시각(초)
    t_new = np.arange(0, t_src[-1] + 1e-9, 1 / target_fps)       # 0, 1/30, 2/30, ... 초
    flat = seq.reshape(len(seq), -1)                             # (T, 99)
    out = np.stack([np.interp(t_new, t_src, flat[:, k])
                    for k in range(flat.shape[1])], axis=1)
    return out.reshape(len(t_new), 33, 3)


def smoothing(seq, window=5, polyorder=2):
    return savgol_filter(seq, window_length=window, polyorder=polyorder, axis=0)


def normalize_upper_body(seq):
    center = (seq[:, 11] + seq[:, 12]) / 2                               # 프레임마다 어깨 가운데
    width = np.median(np.linalg.norm(seq[:, 11] - seq[:, 12], axis=-1))  # 클립의 어깨 너비 한 값
    return (seq - center[:, None]) / width

HAND_OUT_DIR = os.path.join(ROOT, "data", "processed_hands")


def resample_nearest(arr, frames, fps, target_fps=TARGET_FPS):
    """30fps 시각마다 '가장 가까운 원래 프레임'을 그대로 가져온다 (보간 없음)."""
    t_src = frames / fps
    t_new = np.arange(0, t_src[-1] + 1e-9, 1 / target_fps)                 
    idx = np.abs(t_src[None, :] - t_new[:, None]).argmin(axis=1)            # 시각마다 가장 가까운 프레임 번호
    return arr[idx]


def process_hands(hands, frames, fps, width):
    """hands: (T, 2, 21, 3) 미터, 없으면 NaN → (T', 2, 21, 3) 손목 기준, 어깨 너비 단위, 없으면 0"""
    rel = hands - hands[:, :, :1]                  # 손목을 원점으로 → 손 모양만 남음
    rel = resample_nearest(rel, frames, fps)       # 30fps
    if NORMALIZE:
        rel = rel / width                          # 포즈와 같은 단위 (어깨 너비 = 1)
    return np.nan_to_num(rel, nan=0.0)             # 안 잡힌 손 → 0

def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz")))   # 클래스 폴더 안의 npz
    print(f"Found {len(paths)} clips")

    for path in paths:
        cls = os.path.basename(os.path.dirname(path))                    # "hello"
        base = os.path.splitext(os.path.basename(path))[0]               # "hello_01"

        z = np.load(path, allow_pickle=True)
        frames = np.unique(z["data"][:, 0]).astype(int)                  # 사람이 잡힌 프레임 번호
        fps = float(z["meta"][2])

        raw_seq = load_raw_keypoints(path)                               # (T,33,3)
        width = np.median(np.linalg.norm(raw_seq[:, 11] - raw_seq[:, 12], axis=-1))   # 어깨 너비 (m)
        seq = resample_fps(raw_seq, frames, fps)                         # → 30fps
        seq = smoothing(seq, window=5)                                   # 약한 떨림 제거 (팔 포함)
        if NORMALIZE:
            seq = normalize_upper_body(seq)

        out_dir = os.path.join(OUT_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, f"{base}.npy"), seq)
        hands = process_hands(z["hands"], frames, fps, width)            # (T', 2, 21, 3)
        hand_dir = os.path.join(HAND_OUT_DIR, cls)
        os.makedirs(hand_dir, exist_ok=True)
        np.save(os.path.join(hand_dir, f"{base}.npy"), hands)
        print(f"{cls}/{base}: {len(raw_seq)} frames @ {fps:.2f}fps -> {len(seq)} frames @ 30fps")

    print("\nDone processing all keypoint files.")

    # 확인용: 한 클립의 원본과 후처리 결과를 나란히 보기
    # vis = PoseViser(fps=30)
    # sample = os.path.join(OUT_DIR, "hello", "hello_03.npy")
    # raw = load_raw_keypoints(os.path.join(RAW_KEYPOINTS_DIR, "hello", "hello_03.npz"))
    # vis.play_two_sequences(raw * [1, 1, -1], np.load(sample) * [1, 1, -1])


if __name__ == "__main__":
    main()
