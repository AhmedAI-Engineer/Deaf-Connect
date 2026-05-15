"""
extract_from_videos.py
======================
Tumhare selected_words/ folder ke MP4 videos se
2-hand landmarks extract karke naya dataset banata hai.

Run: python extract_from_videos.py
Output: data/dataset_2hand.csv  (126 features per frame)
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# ── Config ────────────────────────────────────────────────────────────────────
VIDEOS_DIR  = "selected_words"   # tumhara folder jahan .mp4 hain
OUTPUT_CSV  = "data/dataset_2hand.csv"
FRAMES_PER_VIDEO = 60            # har video se max 60 frames lo

# ── Setup MediaPipe — 2 HANDS ────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(
    static_image_mode        = False,
    max_num_hands            = 2,        # ← 2 hands
    min_detection_confidence = 0.5,
    min_tracking_confidence  = 0.5,
)

os.makedirs("data", exist_ok=True)

all_rows = []
labels   = sorted([
    f.replace(".mp4","")
    for f in os.listdir(VIDEOS_DIR)
    if f.endswith(".mp4")
])

print(f"Found {len(labels)} videos: {labels}\n")

for label in labels:
    video_path = os.path.join(VIDEOS_DIR, f"{label}.mp4")
    cap        = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step         = max(1, total_frames // FRAMES_PER_VIDEO)

    extracted = 0
    frame_idx = 0

    print(f"Processing: {label}  ({total_frames} total frames)", end="")

    while cap.isOpened() and extracted < FRAMES_PER_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % step != 0:
            continue

        img     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img)

        if not results.multi_hand_landmarks:
            continue

        # ── Build 126-dim feature vector ─────────────────────────────────────
        # Slot 0 = right hand, Slot 1 = left hand
        # If only 1 hand detected, other slot = zeros
        hand_data = {
            "Right": np.zeros(63, dtype=np.float32),
            "Left" : np.zeros(63, dtype=np.float32),
        }

        for i, hl in enumerate(results.multi_hand_landmarks):
            if i >= 2:
                break
            # handedness label
            if results.multi_handedness:
                side = results.multi_handedness[i].classification[0].label
            else:
                side = "Right" if i == 0 else "Left"

            lm = np.array(
                [[p.x, p.y, p.z] for p in hl.landmark],
                dtype=np.float32
            ).flatten()
            hand_data[side] = lm

        # Combine: right(63) + left(63) = 126
        features = np.concatenate([hand_data["Right"], hand_data["Left"]])

        row = features.tolist() + [label]
        all_rows.append(row)
        extracted += 1

    cap.release()
    print(f"  →  {extracted} frames extracted ✅")

# ── Save CSV ─────────────────────────────────────────────────────────────────
right_cols = [f"R_{c}_{i}" for i in range(21) for c in ["x","y","z"]]
left_cols  = [f"L_{c}_{i}" for i in range(21) for c in ["x","y","z"]]
columns    = right_cols + left_cols + ["label"]

df = pd.DataFrame(all_rows, columns=columns)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n{'='*50}")
print(f"  ✅ Dataset saved  : {OUTPUT_CSV}")
print(f"  ✅ Total rows     : {len(df)}")
print(f"  ✅ Features       : {len(df.columns)-1}  (126 = 2 hands)")
print(f"  ✅ Labels         : {sorted(df['label'].unique())}")
print(f"{'='*50}")
print("\nNow run:  python train_2hand.py")
