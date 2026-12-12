from pathlib import Path
from collections import Counter
from importlib import import_module
import sys
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# 학습 때 쓴 함수를 그대로 가져옴 → 전처리가 학습과 똑같음
p1 = import_module("p1_create_raw_keypoints")
p12 = import_module("p1_2_post_processing")
p2 = import_module("p2_create_dataset")
ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_DIR = ROOT / "checkpoints"   # p3가 seed마다 저장한 best_mlp_seed*.pth를 모두 사용 (앙상블)
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
VIDEO_DIR = ROOT / "data" / "raw_videos" / "test"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
OUTPUT_DIR = ROOT / "results" / "demo"

# 데모 영상에 표시할 한국어 이름 (cv2.putText는 한글을 못 그려서 PIL + 한글 글꼴 사용)
KOREAN = {"hello": "안녕하세요", "thanks": "감사합니다", "no": "싫다", "okay": "괜찮다", "idle": "정지"}
FONT_PATH = "C:/Windows/Fonts/malgunbd.ttf"   # 맑은 고딕 굵게 (Windows 기본 글꼴)

# 테스트 영상의 실제 동작 구간 (시작초, 끝초, 라벨) — 데모 화면에 정답을 함께 보여주는 용도, 학습에는 안 씀
# 표에 없는 시간(입장·퇴장, 동작 사이 전환)은 정답을 "-"로 표시
TRUTH = {
    "test1": [(2.4, 4.2, "idle"), (4.3, 7.1, "hello"), (8.6, 10.3, "thanks"), (10.4, 11.9, "idle"),
             (12.2, 13.4, "okay"), (15.2, 17.6, "no"), (17.8, 19.0, "idle")],
    "test2": [(2.0, 2.6, "idle"), (2.7, 4.7, "hello"), (6.0, 7.4, "thanks"), (7.7, 9.4, "idle"),
              (9.8, 11.3, "okay"), (11.8, 12.6, "idle"), (13.0, 15.4, "no"), (15.8, 16.8, "idle")],
    "test3": [(1.8, 3.1, "idle"), (3.3, 5.6, "hello"), (5.9, 6.7, "idle"), (6.9, 8.3, "thanks"),
              (8.6, 9.8, "idle"), (10.0, 11.3, "okay"), (11.6, 12.8, "idle"), (13.1, 15.3, "no"),
              (15.6, 17.0, "idle")],
}
BANNER_H = 230   # 위쪽 검은 띠 높이 (두 줄: 예측 / 정답)


def extract(video_path):
    """영상 → 키포인트 npz (이미 있고 영상보다 새로우면 다시 뽑지 않음, 추출은 1~2분 걸림)
    영상이 없으면(GitHub 저장소에는 영상을 올리지 않음) 저장된 키포인트 npz를 그대로 사용"""
    KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)
    npz = KEYPOINT_DIR / f"{video_path.stem}.npz"
    if not video_path.exists():
        if not npz.exists():
            raise FileNotFoundError(f"{video_path}도 {npz}도 없음 → 테스트 영상이나 키포인트를 넣으세요")
        print(f"영상 없음 → 저장된 키포인트로 예측: {npz.relative_to(ROOT)}")
        return npz
    if not npz.exists() or npz.stat().st_mtime < video_path.stat().st_mtime:   # 없거나, 영상이 더 새로우면 다시 추출
        p1.extract_3d_keypoints(str(video_path), str(KEYPOINT_DIR), video_path.stem)
    return npz


def preprocess(npz):
    """p1_2 main()과 같은 순서: 30fps → 스무딩 → 어깨 기준 정규화, 손도 같은 처리"""
    z = np.load(npz, allow_pickle=True)
    frames = np.unique(z["data"][:, 0]).astype(int)
    fps = float(z["meta"][2])
    raw = p12.load_raw_keypoints(str(npz))
    width = np.median(np.linalg.norm(raw[:, 11] - raw[:, 12], axis=-1))
    motion = p12.resample_fps(raw, frames, fps)
    motion = p12.smoothing(motion, window=5)
    motion = p12.normalize_upper_body(motion)
    hands = p12.process_hands(z["hands"], frames, fps, width)
    return motion, hands


def load_models(input_size, num_classes):
    """p3의 SEEDS 순서대로 모델을 모두 불러옴"""
    seeds = import_module("p3_train_mlp").SEEDS
    models = []
    for seed in seeds:
        path = MODEL_DIR / f"best_mlp_seed{seed}.pth"
        if not path.exists():
            raise FileNotFoundError(f"{path} 없음 → p3_train_mlp.py를 먼저 실행하세요")
        model = ActionMLP(input_size=input_size, num_classes=num_classes)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        models.append(model)
    return models


def predict(models, X):
    """창마다 모델 5개의 확률을 평균 → 이웃 창 3개(앞·자기·뒤) 다수결"""
    with torch.no_grad():
        prob = np.mean([torch.softmax(m(X), dim=1).numpy() for m in models], axis=0)
    pred = prob.argmax(axis=1)
    vote = np.array([Counter(pred[max(0, i - 1): i + 2]).most_common(1)[0][0]
                     for i in range(len(pred))])
    return prob, vote


def truth_at(video_path, t):
    """시각 t의 실제 라벨 (TRUTH 표에 없으면 None)"""
    for start, end, label in TRUTH.get(video_path.stem, []):
        if start <= t <= end:
            return label
    return None


def make_banner(lines, width, height=BANNER_H):
    """검은 띠 위에 흰 한글 글자 여러 줄을 그린 BGR 그림 (같은 글자는 한 번만 그려 재사용)"""
    img = Image.new("RGB", (width, height), (0, 0, 0))
    font = ImageFont.truetype(FONT_PATH, 75)
    draw = ImageDraw.Draw(img)
    for k, text in enumerate(lines):
        draw.text((30, height * (2 * k + 1) // (2 * len(lines))), text, font=font, fill=(255, 255, 255), anchor="lm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def make_demo(video_path, vote, prob, id_to_label, out_path):
    """원본 영상 위에 그 시각의 예측(한국어 이름 + 확률)과 정답을 적은 MP4"""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = None
    banners = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        w = int(round((t - 0.5) * 30 / p2.STRIDE))       # 이 시각이 가운데에 오는 창 번호
        w = min(max(w, 0), len(vote) - 1)
        label = id_to_label[vote[w]]
        conf = prob[w][vote[w]]
        true = truth_at(video_path, t)
        lines = (f"예측: {KOREAN.get(label, label)} {conf:.2f}",
                 f"정답: {KOREAN.get(true, true) if true else '-'}")
        if lines not in banners:
            banners[lines] = make_banner(lines, frame.shape[1])
        frame[:BANNER_H] = banners[lines]
        if writer is None:
            h, wd = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
    print(f"Demo saved: {out_path}")

def run_one(video_path, labels, id_to_label):
    """영상(또는 키포인트) 하나: 추출 → 전처리 → 예측 → 출력 → 데모 영상"""
    npz = extract(video_path)
    motion, hands = preprocess(npz)
    X = torch.tensor(np.asarray(p2.create_sequences(motion, hands), dtype=np.float32))   # (창 수, 30, 68)

    models = load_models(X.shape[1] * X.shape[2], len(labels))     # 30 × 68
    prob, vote = predict(models, X)

    print(f"\nInput: {video_path.name}, {len(motion)} frames @ 30fps, {len(X)} windows, ensemble of {len(models)} models")
    print("\nWindow predictions (after 3-window vote):")
    for i in range(len(vote)):
        s = i * p2.STRIDE / 30
        print(f"  {s:5.1f}-{s + 1:5.1f}s  {id_to_label[vote[i]]:<7} {prob[i][vote[i]]:.2f}")

    # 같은 답이 이어지는 창들을 한 구간으로 묶어서 출력
    print("\nSegments:")
    start = 0
    for i in range(1, len(vote) + 1):
        if i == len(vote) or vote[i] != vote[start]:
            print(f"  {start * 0.5:5.1f}-{(i - 1) * 0.5 + 1:5.1f}s  {id_to_label[vote[start]]}")
            start = i

    # 데모 영상은 원본 영상 위에 글자를 쓰는 것이라 영상이 있을 때만 만듦
    if video_path.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        make_demo(video_path, vote, prob, id_to_label, OUTPUT_DIR / f"{video_path.stem}_demo.mp4")
    else:
        print(f"\n영상이 없어 데모 영상은 만들지 않음 ({video_path.name}을 data/raw_videos/test/에 넣으면 생성)")

def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:   # 영상이 없으면(제출 저장소) 저장된 키포인트마다 같은 이름의 "가상 영상 경로"를 만듦
        videos = [VIDEO_DIR / f"{npz.stem}.mp4" for npz in sorted(KEYPOINT_DIR.glob("*.npz"))]

    for video_path in videos:
        print(f"\n========== {video_path.stem} ==========")
        run_one(video_path, labels, id_to_label)


if __name__ == "__main__":
    main()
