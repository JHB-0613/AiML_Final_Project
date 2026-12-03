import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

from scipy.signal import savgol_filter
from scipy.ndimage import median_filter, percentile_filter

# BlazePose 관절 번호 묶음
ARM_CHAINS = [(11, 13), (13, 15), (12, 14), (14, 16)]   # (부모, 자식): 어깨→팔꿈치→손목 (왼쪽, 오른쪽)
HAND_OF_WRIST = {15: [17, 19, 21], 16: [18, 20, 22]}    # 손목에 붙은 손가락 관절 (왼쪽, 오른쪽)
ARM_JOINTS = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]   # 팔꿈치부터 손끝까지
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]                  
LEFT_FOOT = [27, 29, 31]                                # 발목·뒤꿈치·발끝
RIGHT_FOOT = [28, 30, 32]
GRAVITY = 9.81     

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

def load_image_keypoints(npz_path): #2D 좌표 읽기
    z = np.load(npz_path, allow_pickle=True)
    if "img" not in z.files:
        return None, None
    return z["img"], z["meta"]      # (T, 33, 4), [W, H, fps]

def smoothing(seq, window=7, polyorder=2, exclude=()):
    out = savgol_filter(seq, window_length=window, polyorder=polyorder, axis=0)
    if len(exclude) > 0:
        out[:, list(exclude)] = seq[:, list(exclude)]
    return out

def smooth_bone_directions(seq, window=9, polyorder=2):
    out = seq.copy()
    for parent, child in ARM_CHAINS:
        bone = seq[:, child] - seq[:, parent]              # (T, 3) 뼈 벡터
        length = np.median(np.linalg.norm(bone, axis=-1))  # 뼈 길이
        unit = bone / np.linalg.norm(bone, axis=-1, keepdims=True)   # 방향(단위벡터)
        unit_s = savgol_filter(unit, window_length=window, polyorder=polyorder, axis=0)
        unit_s /= np.linalg.norm(unit_s, axis=-1, keepdims=True)     # smoothing 후 다시 길이 1로
        out[:, child] = out[:, parent] + unit_s * length   # 부모에서 다시 뻗기
    for wrist, hands in HAND_OF_WRIST.items():             # 손가락은 손목과 함께 이동
        out[:, hands] = seq[:, hands] - seq[:, [wrist]] + out[:, [wrist]]
    return out

def detect_jumps_2d(img, world, meta, min_h=0.05, win_s=1.0, min_s=0.1):
    W, H, fps = meta
    px = np.stack([img[..., 0] * W, img[..., 1] * H], axis=-1)      # 정규화 → 픽셀 (y는 아래가 +)

    # 픽셀 → 미터 변환 비율: 몸통(어깨 중심~골반 중심) 길이를 world(m)와 화면(px)에서 비교
    def mid(a, i, j):
        return (a[:, i] + a[:, j]) / 2 # 왼쪽 어께와 오른쪽 어께의 가운데
    torso_px = np.linalg.norm(mid(px, 11, 12) - mid(px, 23, 24), axis=-1)
    torso_m = np.linalg.norm(mid(world[..., :2], 11, 12) - mid(world[..., :2], 23, 24), axis=-1)
    m_per_px = median_filter(torso_m / torso_px, size=int(fps // 2) | 1)   # 0.5초 이동 중앙값 size=int(fps // 2) | 1개 중 중앙값

    # 낮은 쪽 발의 화면 높이 (픽셀 y가 클수록 아래)
    foot_L = px[:, LEFT_FOOT, 1].max(axis=1)
    foot_R = px[:, RIGHT_FOOT, 1].max(axis=1)
    lower = np.maximum(foot_L, foot_R)              # 두 발 중 더 낮은 발 = '두 발 다 떴는지'의 기준 y가 아래로 +값

    win = int(win_s * fps) | 1
    floor = percentile_filter(lower, 90, size=win, mode="nearest")
    lift = (floor - lower) * m_per_px               # 낮은 발이 바닥선보다 몇 m 위에 있는지

    # min_h 이상 뜬 상태가 min_s초 이상 이어진 구간만 점프로 인정 (한 프레임 튀는 값 제거)
    air = lift > min_h
    min_len = max(1, int(round(min_s * fps)))
    segments, start = [], None
    for i, a in enumerate(np.append(air, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            if i - start >= min_len:
                segments.append((start, i - 1))
            start = None

    # 골반의 화면 위치를 미터로 → 점프 높이 상한(hip_h), 좌우 이동(hip_x)에 사용
    hip = mid(px, 23, 24)                          # 화면 속 골반 가운데 (x, y) 픽셀
    hip_h = -hip[:, 1] * m_per_px                  # 골반 높이 (m). 화면 y는 아래가 +라서 - 붙여 위를 +로
    hip_x = (hip[:, 0] - W / 2) * m_per_px         # 화면 가운데 기준 좌우 위치 (m)
    return segments, lift, hip_h, hip_x

def create_floor_jump_target(seq, smooth_window=9):
    out = seq.copy()
    ground = seq[:, FOOT_JOINTS, 1].min(axis=1)            # 프레임마다 가장 낮은 발 관절의 y
    ground_s = savgol_filter(ground, window_length=smooth_window, polyorder=2)
    offset = np.minimum(ground, ground_s)
    out[:, :, 1] -= offset[:, None]
    return out

def add_jump_flight(seq, segments, fps, hip_h):
    out = seq.copy()
    pelvis = (seq[:, 23, 1] + seq[:, 24, 1]) / 2       # 지금 3D 골반 높이
    for s, e in segments:
        T = (e - s + 2) / fps                      # 이륙은 s-1과 s 사이, 착지는 e와 e+1 사이로 봄
        k = np.arange(s, e + 1)
        tau = (k - (s - 1)) / fps                  # 이륙 후 경과 시간
        parabola = 0.5 * GRAVITY * tau * (T - tau)                        # 물리적으로 가능한 최대 높이
        follow = pelvis[s - 1] + (hip_h[k] - hip_h[s - 1]) - pelvis[k]    # 영상 골반을 따라가려면 올릴 양
        lift = np.clip(np.minimum(parabola, follow), 0, None)             # 둘 중 작은 값, 음수는 0
        out[k, :, 1] += lift[:, None]
    return out

def add_root_motion_x(seq, hip_x, window=9):
    out = seq.copy()
    root = savgol_filter(hip_x - hip_x[0], window_length=window, polyorder=2)   # 첫 장면을 0으로, 떨림 제거
    out[:, :, 0] += root[:, None]
    return out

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

        # ---------------------------------------
        # 3) My post-processing (enhanced)
        # ---------------------------------------
        img_seq, meta = load_image_keypoints(path)

        # 떨림 제거 → 팔 복원 → 바닥 맞추기 → 점프
        enhanced = smoothing(raw_seq, window=7, exclude=ARM_JOINTS)
        enhanced = smooth_bone_directions(enhanced, window=9)
        enhanced = create_floor_jump_target(enhanced, smooth_window=9)

        jump_segments = []
        if img_seq is not None:
            fps = meta[2]
            jump_segments, _, hip_h, hip_x = detect_jumps_2d(img_seq, raw_seq, meta)
            enhanced = add_jump_flight(enhanced, jump_segments, fps, hip_h)
            enhanced = add_root_motion_x(enhanced, hip_x)
            print("Jumps:", [(s, e, f"{s / fps:.2f}-{e / fps:.2f}s") for s, e in jump_segments])
        else:
            print("No 2D keypoints (img) in npz -> jump step skipped")

        np.save(os.path.join(OUT_DIR, f"{base}_enhanced.npy"), enhanced)
        export_unity_csv(enhanced, os.path.join(OUT_DIR, f"{base}_enhanced.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=30)
    name = "./data/processed/モーションアクターがレゼダンスを踊ってみた_#レゼダンス_#chainsawman_#anime_#irisout_#米津玄師_#fyp"
    vis.play_two_sequences(np.load(name + "_target.npy") * [1, 1, -1], np.load(name + "_enhanced.npy") * [1, 1, -1])
    # raw = np.load("./data/processed/モーションアクターがレゼダンスを踊ってみた_#レゼダンス_#chainsawman_#anime_#irisout_#米津玄師_#fyp_enhanced.npy")
    # print(raw.shape)
    # vis.play_sequence(raw * [1, 1, -1])       # Viser(오른손 좌표계)용으로 z만 뒤집어 표시

if __name__ == "__main__":
    main()
