"""
train_model.py
==============
Run this file to train the sign language model.
Command:  python train_model.py
Output:   model/sign_model.h5
"""

import os, sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ── Config ────────────────────────────────────────
DATA_PATH   = "data/dataset_filtered.csv"
MODEL_PATH  = "model/sign_model.h5"
LABELS_PATH = "labels.py"

AUGMENT_FACTOR = 6      # Har sample ko 6x augment karo (data kam hai)
NOISE_LEVEL    = 0.005  # Augmentation noise
TARGET_ACC     = 0.90   # 90% accuracy target
# ──────────────────────────────────────────────────

print("=" * 55)
print("  Deaf Connect — Model Training")
print("=" * 55)

# ── Step 1: Load Data ─────────────────────────────
print("\n[1/6] Data load ho raha hai...")
if not os.path.exists(DATA_PATH):
    print(f"  ❌ Dataset file not found: '{DATA_PATH}'")
    print("     Please place 'dataset_filtered.csv' inside 'data/' or run the dataset builder first.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)

from labels import labels
print(f"  ✅ Rows     : {len(df)}")
print(f"  ✅ Labels   : {len(labels)}")
print(f"  ✅ Classes  : {labels}")

# ── Step 2: Train / Test Split (Leakage-Free) ─────
print("\n[2/6] Train/test split ho raha hai (before augmentation)...")

X_raw = df.drop("label", axis=1).values.astype(np.float32)
y_raw = df["label"].values

le = LabelEncoder()
le.fit(labels)
y_enc = le.transform(y_raw)

X_train_raw, X_test, y_train_enc, y_test_enc = train_test_split(
    X_raw, y_enc,
    test_size=0.15,
    stratify=y_enc,
    random_state=42
)

# ── Step 3: Balance + Augment (Train Only) ────────
print("\n[3/6] Training data balance aur augment ho raha hai...")

# Balance classes — upsample minority classes in X_train only
X_balanced, y_balanced = [], []
max_count = max([np.sum(y_train_enc == i) for i in range(len(labels))])

for i in range(len(labels)):
    idx = np.where(y_train_enc == i)[0]
    if len(idx) == 0:
        continue
    if len(idx) < max_count:
        idx_up = resample(idx, replace=True, n_samples=max_count, random_state=42)
    else:
        idx_up = idx
    X_balanced.append(X_train_raw[idx_up])
    y_balanced.append(np.full(max_count, i))

X_bal = np.vstack(X_balanced).astype(np.float32)
y_bal = np.concatenate(y_balanced)

# Augment — noise add karo (training set only)
np.random.seed(42)
X_aug = [X_bal]
y_aug = [y_bal]

for _ in range(AUGMENT_FACTOR - 1):
    noise = np.random.normal(0, NOISE_LEVEL, X_bal.shape).astype(np.float32)
    X_aug.append(X_bal + noise)
    y_aug.append(y_bal)

X_train = np.vstack(X_aug)
y_train_aug = np.concatenate(y_aug)

y_train = to_categorical(y_train_aug, num_classes=len(labels))
y_test  = to_categorical(y_test_enc, num_classes=len(labels))

print(f"  ✅ Original rows      : {len(df)}")
print(f"  ✅ Train (raw)        : {len(X_train_raw)} rows")
print(f"  ✅ Train (augmented)  : {len(X_train)} rows")
print(f"  ✅ Test (unaugmented) : {len(X_test)} rows")
print(f"  ✅ Input shape        : {X_train.shape[1]}")

# ── Step 4: Model ─────────────────────────────────
print("\n[4/6] Model ban raha hai...")

model = Sequential([
    # Input layer
    Dense(512, activation="relu", input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.4),

    # Hidden 1
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.35),

    # Hidden 2
    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    # Hidden 3
    Dense(64, activation="relu"),
    Dropout(0.2),

    # Output
    Dense(len(labels), activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── Step 5: Train ─────────────────────────────────
print("\n[5/6] Training shuru...")

callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=200,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# ── Step 6: Save + Report ─────────────────────────
print("\n[6/6] Model save ho raha hai...")

os.makedirs("model", exist_ok=True)
model.save(MODEL_PATH)

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print("\n" + "=" * 55)
print(f"  🎯 Final Test Accuracy : {acc*100:.1f}%")
print(f"  📉 Final Loss          : {loss:.4f}")
print(f"  💾 Model saved at      : {MODEL_PATH}")
print("=" * 55)

if acc >= TARGET_ACC:
    print(f"\n  ✅ Target {TARGET_ACC*100:.0f}% achieved! Model ready hai.")
else:
    print(f"\n  ⚠️  Accuracy {acc*100:.1f}% — thodi kam hai.")
    print("      Tip: train_model.py dobara chalao, improve ho sakta hai.")
