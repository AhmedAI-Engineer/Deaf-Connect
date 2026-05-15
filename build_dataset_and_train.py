"""
build_dataset_and_train.py
==========================
Ek hi script mein sab kuch:
1. selected_words/ videos se frames extract karo
2. Heavy augmentation (rotation, scale, flip, noise, crop simulation)
3. Model train karo — target 80-85% real-time accuracy

Run: python build_dataset_and_train.py
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Dense, Dropout, BatchNormalization,
                                     GaussianNoise)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

# ─── CONFIG ──────────────────────────────────────────────────────────────────
VIDEOS_DIR       = "selected_words"
OUTPUT_CSV       = "data/dataset_2hand.csv"
MODEL_SAVE_PATH  = "model/sign_model.h5"
FRAMES_PER_VIDEO = 120        # extract up to 120 frames per video
AUGMENT_COPIES   = 25         # each real frame → 25 augmented versions
NOISE_STD        = 0.008      # landmark jitter noise

LABELS = sorted([
    "accident","breathe","can","drink",
    "family","go","help","lonely",
    "mother","now","store","support",
    "we","what","who","wrong",
])

# ─── MEDIAPIPE SETUP ─────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode        = False,
    max_num_hands            = 2,
    min_detection_confidence = 0.35,   # low threshold — catch more frames
    min_tracking_confidence  = 0.35,
)
mp_draw = mp.solutions.drawing_utils

os.makedirs("data",  exist_ok=True)
os.makedirs("model", exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
#  STEP 1 — EXTRACT RAW LANDMARKS FROM VIDEOS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1: Extracting landmarks from videos")
print("="*60)

def extract_hand_features(results):
    """Extract 126-dim feature from mediapipe results (right+left hands)."""
    hand_feats = {
        "Right": np.zeros(63, dtype=np.float32),
        "Left" : np.zeros(63, dtype=np.float32),
    }
    if not results.multi_hand_landmarks:
        return None

    for i, hl in enumerate(results.multi_hand_landmarks):
        if i >= 2:
            break
        if results.multi_handedness:
            side = results.multi_handedness[i].classification[0].label
        else:
            side = "Right" if i == 0 else "Left"
        hand_feats[side] = np.array(
            [[p.x, p.y, p.z] for p in hl.landmark],
            dtype=np.float32
        ).flatten()

    combined = np.concatenate([hand_feats["Right"], hand_feats["Left"]])
    # If both hands are zero (no detection), skip
    if np.all(combined == 0):
        return None
    return combined

raw_data = []   # list of (features_126, label)
available_labels = []

for label in LABELS:
    video_path = os.path.join(VIDEOS_DIR, f"{label}.mp4")
    if not os.path.exists(video_path):
        print(f"  ⚠️  {label}.mp4 not found — skipping")
        continue

    available_labels.append(label)
    cap         = cv2.VideoCapture(video_path)
    total_f     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample evenly across whole video
    step        = max(1, total_f // FRAMES_PER_VIDEO)
    extracted   = 0
    frame_idx   = 0

    print(f"  {label:<12} ({total_f} frames) ", end="", flush=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % step != 0:
            continue

        # Try multiple preprocessing to get more detections
        variants = [
            frame,
            cv2.flip(frame, 1),                           # mirror
            cv2.convertScaleAbs(frame, alpha=1.3, beta=20), # brighter
            cv2.convertScaleAbs(frame, alpha=0.8, beta=0),  # darker
        ]
        for variant in variants:
            img     = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(img)
            feats   = extract_hand_features(results)
            if feats is not None:
                raw_data.append((feats, label))
                extracted += 1
                break   # one successful extraction per frame is enough

    cap.release()
    print(f"→ {extracted} frames extracted ✅")

print(f"\n  Total raw samples: {len(raw_data)}")
print(f"  Labels found: {available_labels}")

if len(raw_data) == 0:
    print("\n❌ No data extracted! Check VIDEOS_DIR path.")
    exit(1)

# ═════════════════════════════════════════════════════════════════════════════
#  STEP 2 — HEAVY AUGMENTATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2: Heavy augmentation")
print("="*60)

def augment_landmarks(feats: np.ndarray, n: int = 25) -> list:
    """
    Generate n augmented versions of a 126-dim landmark vector.
    Techniques: noise, scale, shift, rotation (in 2D), dropout.
    """
    augmented = []
    # Split into right(63) and left(63) — each has 21 * (x,y,z)
    right = feats[:63].reshape(21, 3)
    left  = feats[63:].reshape(21, 3)

    for _ in range(n):
        r = right.copy()
        l = left.copy()

        # 1. Gaussian noise
        noise_r = np.random.normal(0, NOISE_STD, r.shape).astype(np.float32)
        noise_l = np.random.normal(0, NOISE_STD, l.shape).astype(np.float32)
        r += noise_r
        l += noise_l

        # 2. Random scale (simulate hand closer/farther)
        scale = np.random.uniform(0.85, 1.15)
        r *= scale
        l *= scale

        # 3. Random translation (simulate hand position shift)
        shift_x = np.random.uniform(-0.08, 0.08)
        shift_y = np.random.uniform(-0.08, 0.08)
        r[:, 0] += shift_x;  r[:, 1] += shift_y
        l[:, 0] += shift_x;  l[:, 1] += shift_y

        # 4. Random 2D rotation around wrist (landmark 0)
        angle = np.random.uniform(-15, 15) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        for pts in [r, l]:
            if np.any(pts != 0):   # only rotate if hand exists
                cx, cy = pts[0, 0], pts[0, 1]
                pts[:, 0] -= cx;  pts[:, 1] -= cy
                x_rot =  pts[:, 0] * cos_a - pts[:, 1] * sin_a
                y_rot =  pts[:, 0] * sin_a + pts[:, 1] * cos_a
                pts[:, 0] = x_rot + cx
                pts[:, 1] = y_rot + cy

        # 5. Random landmark dropout (simulate partial occlusion)
        if np.random.rand() < 0.3:
            drop_idx = np.random.choice(21, size=2, replace=False)
            r[drop_idx] = 0
        if np.random.rand() < 0.3:
            drop_idx = np.random.choice(21, size=2, replace=False)
            l[drop_idx] = 0

        combined = np.concatenate([r.flatten(), l.flatten()])
        augmented.append(combined)

    return augmented

X_aug, y_aug = [], []

for feats, label in raw_data:
    # Keep original
    X_aug.append(feats)
    y_aug.append(label)
    # Add augmented copies
    for aug in augment_landmarks(feats, n=AUGMENT_COPIES):
        X_aug.append(aug.astype(np.float32))
        y_aug.append(label)

X_aug = np.array(X_aug, dtype=np.float32)
y_aug = np.array(y_aug)

print(f"  Original samples : {len(raw_data)}")
print(f"  After augment    : {len(X_aug)}  ({AUGMENT_COPIES}x per sample)")

# Save CSV
right_cols = [f"R_{c}{i}" for i in range(21) for c in ["x","y","z"]]
left_cols  = [f"L_{c}{i}" for i in range(21) for c in ["x","y","z"]]
df_save    = pd.DataFrame(X_aug, columns=right_cols+left_cols)
df_save["label"] = y_aug
df_save.to_csv(OUTPUT_CSV, index=False)
print(f"  Saved → {OUTPUT_CSV}")

# Per-label counts
print("\n  Samples per label:")
for lbl in sorted(set(y_aug)):
    count = np.sum(y_aug == lbl)
    print(f"    {lbl:<12}: {count}")

# ═════════════════════════════════════════════════════════════════════════════
#  STEP 3 — BALANCE CLASSES
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3: Balancing classes")
print("="*60)

le = LabelEncoder()
le.fit(available_labels)
y_enc = le.transform(y_aug)

n_classes = len(available_labels)
max_count = max([np.sum(y_enc == i) for i in range(n_classes)])

X_bal, y_bal = [], []
for i in range(n_classes):
    idx    = np.where(y_enc == i)[0]
    idx_up = resample(idx, replace=True, n_samples=max_count, random_state=42)
    X_bal.append(X_aug[idx_up])
    y_bal.append(np.full(max_count, i))

X_bal = np.vstack(X_bal)
y_bal = np.concatenate(y_bal)
print(f"  Balanced: {len(X_bal)} samples  ({n_classes} classes × {max_count} each)")

# Save label encoder
with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
print(f"  Label encoder saved → model/label_encoder.pkl")

# ═════════════════════════════════════════════════════════════════════════════
#  STEP 4 — TRAIN
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4: Training model")
print("="*60)

y_cat = to_categorical(y_bal, num_classes=n_classes)
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_cat,
    test_size    = 0.15,
    random_state = 42,
    stratify     = y_bal,
)
print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")
print(f"  Input features: {X_train.shape[1]}")

# Model — deep enough to learn complex 2-hand patterns
model = Sequential([
    GaussianNoise(0.005, input_shape=(126,)),  # extra noise layer = regularisation

    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.45),

    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.40),

    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.35),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.30),

    Dense(64, activation="relu"),
    Dropout(0.20),

    Dense(n_classes, activation="softmax"),
])

model.compile(
    optimizer = Adam(learning_rate=0.001),
    loss      = "categorical_crossentropy",
    metrics   = ["accuracy"],
)
model.summary()

callbacks = [
    EarlyStopping(
        monitor             = "val_accuracy",
        patience            = 25,
        restore_best_weights= True,
        verbose             = 1,
    ),
    ReduceLROnPlateau(
        monitor  = "val_loss",
        factor   = 0.4,
        patience = 10,
        min_lr   = 1e-7,
        verbose  = 1,
    ),
]

print("\n🚀 Training started...")
history = model.fit(
    X_train, y_train,
    validation_data = (X_test, y_test),
    epochs          = 300,
    batch_size      = 32,   # smaller batch = better generalisation
    callbacks       = callbacks,
    verbose         = 1,
)

# ─── Save ────────────────────────────────────────────────────────────────────
model.save(MODEL_SAVE_PATH)
loss, acc = model.evaluate(X_test, y_test, verbose=0)

print(f"\n{'='*60}")
print(f"  🎯 Test Accuracy  : {acc*100:.1f}%")
print(f"  📉 Test Loss      : {loss:.4f}")
print(f"  💾 Model saved    : {MODEL_SAVE_PATH}")
print(f"  💾 Labels saved   : model/label_encoder.pkl")
print(f"{'='*60}")

# Save label list for app
used_labels = list(le.classes_)
with open("labels.py", "w") as f:
    f.write(f"# Auto-generated by build_dataset_and_train.py\n")
    f.write(f"labels = {used_labels}\n")
print(f"  💾 labels.py updated: {used_labels}")

if acc >= 0.80:
    print(f"\n  ✅ 80%+ achieved on test set!")
    print(f"  Real-time expected: 75-85% (your hand may vary slightly)")
else:
    print(f"\n  ⚠️  Below 80% — try running again or lower confidence in app")
print(f"\n  Now run:  streamlit run app_final.py")
