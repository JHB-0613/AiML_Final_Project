# scripts/p1_create_raw_keypoints.py

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

mp_hands = mp.solutions.hands

def match_hands(hand_res, pose_img):
    """
    손 인식 결과를 포즈 손목(15번=왼쪽, 16번=오른쪽) 중 가까운 쪽에 배정한다.
    반환: (2, 21, 3) — [0]=왼손, [1]=오른손. 잡히지 않은 손은 NaN.
    """
    out = np.full((2, 21, 3), np.nan)
    if not hand_res.multi_hand_landmarks:
        return out
    wrists = np.array([pose_img[15][:2], pose_img[16][:2]])          # 화면 속 포즈 왼/오른 손목 (x, y)
    for img_lm, world_lm in zip(hand_res.multi_hand_landmarks,
                                hand_res.multi_hand_world_landmarks):
        w = np.array([img_lm.landmark[0].x, img_lm.landmark[0].y])  # 이 손의 손목이 화면 어디 있나
        side = int(np.argmin(np.linalg.norm(wrists - w, axis=1)))   # 더 가까운 쪽: 0=왼, 1=오른
        if np.isnan(out[side, 0, 0]):                                # 두 손이 같은 쪽으로 몰리면 먼저 것만
            out[side] = [[lm.x, lm.y, lm.z] for lm in world_lm.landmark]
    return out

def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)     # 휴대폰 영상의 회전 정보 적용
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    img_seq = []      #프레임마다 x, y, z, visibility
    hand_seq = []
    img_frames = []   

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
            if res.pose_landmarks:
                img_seq.append([[lm.x, lm.y, lm.z, lm.visibility]
                                for lm in res.pose_landmarks.landmark])
            else:
                img_seq.append([[np.nan] * 4] * 33)
            img_frames.append(frame_idx)

            hand_res = hands_model.process(rgb)
            hand_seq.append(match_hands(hand_res, img_seq[-1]))

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()  
    hands_model.close()
    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path,
         data=df.to_numpy(),
         img=np.array(img_seq, dtype=np.float64),
         img_frame=np.array(img_frames, dtype=np.int64),
         hands=np.array(hand_seq, dtype=np.float64), 
         meta=np.array([width, height, fps], dtype=np.float64))
    print(f"📌 Saved 3D keypoints → {out_path}")

def extract_local_video(filename):
    video_path = os.path.join(RAW_VIDEO_DIR, f"{filename}.mp4")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)
    extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, filename)

def main():
    CLASSES = ["hello", "thanks", "okay", "no", "idle"]

    local_videos = []
    for c in CLASSES:
        for f in sorted(glob.glob(os.path.join(RAW_VIDEO_DIR, c, "*.mp4"))):
            name = os.path.splitext(os.path.basename(f))[0]
            local_videos.append(f"{c}/{name}")
    print(f"클립 {len(local_videos)}개 추출")

    for filename in local_videos:
        extract_local_video(filename)


if __name__ == "__main__":
    main()
