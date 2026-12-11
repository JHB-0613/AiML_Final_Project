
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

VAL_VIDEOS = {"hello_05", "idle_04", "no_03", "okay_03", "thanks_01"}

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

UPPER_BODY = list(range(23))    # 0~22번 관절만 사용 (엉덩이, 무릎, 발목 제외)

HAND_DIR = ROOT / "data" / "processed_hands"
USE_HANDS = True

TIPS = [4, 8, 12, 16, 20]     # 엄지·검지·중지·약지·새끼 손끝 번호


def unit(v):
    """길이 1인 방향 화살표로 바꾼다 (길이 0이면 0 그대로)"""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def hand_features(hands):
    """hands (T,2,21,3) → (T,22): 손마다 손가락 펴짐 5 + 손 방향 3 + 손바닥 방향 3"""
    size = np.linalg.norm(hands[:, :, 9], axis=-1, keepdims=True)                     # 손목→중지 뿌리 = 손 크기
    fingers = np.linalg.norm(hands[:, :, TIPS], axis=-1) / np.maximum(size, 1e-6)    # (T,2,5)
    up = unit(hands[:, :, 9])                                                         # (T,2,3)
    normal = unit(np.cross(hands[:, :, 5], hands[:, :, 17]))                          # (T,2,3)
    return np.concatenate([fingers, up, normal], axis=-1).reshape(len(hands), -1)    # (T,22)

AUGMENT_MIRROR = True   # 학습 데이터에 좌우 반전본 추가

# BlazePose 좌우 짝
POSE_FLIP_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]


def mirror(motion, hands=None):
    """좌우 반전: 거울에 비친 모습. motion (T,33,3), hands (T,2,21,3) 또는 None"""
    m = motion.copy()
    m[:, :, 0] *= -1                       # ① x 부호 반전 (몸 왼쪽 ↔ 오른쪽)
    for a, b in POSE_FLIP_PAIRS:           # ② 왼쪽·오른쪽 관절 번호 교환 (15 왼손목 ↔ 16 오른손목 등)
        m[:, [a, b]] = m[:, [b, a]]
    if hands is None:
        return m, None
    h = hands.copy()
    h[..., 0] *= -1                        # ① 손 모양도 x 반전 (왼손 모양 → 오른손 모양)
    h = h[:, [1, 0]]                       # ② [왼손, 오른손] 자리 교환
    return m, h

def create_sequences(motion, hands=None):
    """
    motion: (T, 33, 3), hands: (T, 2, 21, 3) 또는 None
    return: (N, SEQ_LENGTH, 46) 또는 (N, SEQ_LENGTH, 46 + 22)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    feat = motion[:, UPPER_BODY, :2].reshape(len(motion), -1)   # (T, 46) 깊이 z는 추정 오차가 커서 제외
    if hands is not None:
        if len(hands) != len(motion):
            raise ValueError(f"Frame mismatch: motion {len(motion)}, hands {len(hands)}")
        feat = np.concatenate([feat, hand_features(hands)], axis=1)    # (T, 46 + 22 = 68)

    sequences = []

    for start in range(0, len(feat) - SEQ_LENGTH + 1, STRIDE):
        sequences.append(feat[start:start + SEQ_LENGTH])

    return sequences


def build_dataset():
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
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        val_paths = [p for p in paths if p.stem in VAL_VIDEOS]
        train_paths = [p for p in paths if p.stem not in VAL_VIDEOS]

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                # 특징: 상체 포즈 xy 46 + 손 특징 22 = 68 (create_sequences 참고)
                motion = load_raw_keypoints(path)
                hands = None
                if USE_HANDS:
                    hands = np.load(HAND_DIR / class_dir.name / f"{path.stem}.npy")
                sequences = create_sequences(motion, hands)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                    if AUGMENT_MIRROR:
                        m_motion, m_hands = mirror(motion, hands)
                        m_seq = create_sequences(m_motion, m_hands)
                        X_train.extend(m_seq)
                        y_train.extend([label] * len(m_seq))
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
