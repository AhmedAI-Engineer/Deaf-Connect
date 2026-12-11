# Deaf Connect AI — Bidirectional Sign Language Communication System

[![Live Web Showcase & Studio](https://img.shields.io/badge/Live_Web_Showcase_%26_Studio-deaf--connect--ai--website.vercel.app-6366f1?style=for-the-badge&logo=vercel&logoColor=white)](https://deaf-connect-ai-website.vercel.app/)
[![FastAPI Backend](https://img.shields.io/badge/FastAPI_Backend-Deaf--Connect--AI--FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI)
[![UET Lahore FYP](https://img.shields.io/badge/UET_Lahore_FYP-Grade_A-10b981?style=for-the-badge)](#architecture--key-capabilities)
[![Accuracy](https://img.shields.io/badge/Test_Accuracy-85--95%25_(16_Signs)-0ea5e9?style=for-the-badge)](#model--training-pipeline-train_modelpy-build_finalpy)

Real-time bidirectional assistive communication platform translating **sign language to spoken audio** and **speech to text** using MediaPipe two-hand 3D landmark tracking (`126-D`), a 5-layer Keras/TensorFlow Dense Neural Network (`85–95%` held-out test accuracy across 16 signs), offline `pyttsx3` speech synthesis (`148 WPM`), and `16 kHz` speech recognition. Built as the Final Year Project (**UET Lahore — Grade A**).

---

## Live Web Showcase & Interactive Studio

Explore the full architecture presentation and test all three communication modules directly in your browser—no local Python installation required:

- **Live Web App & Interactive Studio:** **[deaf-connect-ai-website.vercel.app](https://deaf-connect-ai-website.vercel.app/)** ([Jump straight to `#studio`](https://deaf-connect-ai-website.vercel.app/#studio))
- **Web Frontend Repository:** [AhmedAI-Engineer/Deaf-Connect-AI-Website](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-Website)
- **FastAPI REST Inference Wrapper:** [AhmedAI-Engineer/Deaf-Connect-AI-FastAPI](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI)

### Three Interactive Browser Tabs (`#studio`)
1. **Tab 1 — Sign → Sentence → Speech Studio:** Real-time browser MediaPipe Hands `21 × 2` skeleton tracker & live `126-D` coordinate telemetry (`Right [0..62]` + `Left [63..125]`), one-click **16-Sign Composer**, `WARMUP_F = 20` / `CONF ≥ 0.72` / `STABILITY = 6` / `COOLDOWN = 1.5s` temporal gate, `MAX_W = 3` word buffer, all 10 curated `_SENT_MAP` templates + `build_sentence()` fallback, `148 WPM` Web Speech TTS, and optional live hookup to `Deaf-Connect-AI-FastAPI` (`POST /predict`, `POST /speak`).
2. **Tab 2 — Voice → Text (`16 kHz` STT) Captions:** Browser `SpeechRecognition` live microphone captioning for hearing-to-deaf dialogue, 1-click sample phrase streaming demos, and `.wav` upload support for `POST /transcribe`.
3. **Tab 3 — 16-Sign Visual Guide (`SIGN_GUIDE`):** Searchable, category-filtered reference cards for all 16 signs with exact hand-gesture instructions, `+ Add to Buffer`, and instant audio pronunciation.

| Component | Repository / URL | Runtime Role |
| :--- | :--- | :--- |
| **Desktop Streamlit Suite** | `AhmedAI-Engineer/Deaf-Connect` (this repo) | Local `cv2.VideoCapture` webcam + `sounddevice` `16 kHz` mic + offline `pyttsx3` TTS (`app_final.py`) |
| **Live Web Showcase & Studio** | [deaf-connect-ai-website.vercel.app](https://deaf-connect-ai-website.vercel.app/) | Interactive browser studio (MediaPipe Hands JS + Web Speech) & complete technical documentation |
| **FastAPI Inference Backend** | [Deaf-Connect-AI-FastAPI](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI) | REST API serving `sign_model.h5` (`/health`, `/labels`, `/sentences`, `/predict`, `/build-sentence`, `/speak`, `/transcribe`) |

---

## Key System Metrics

| Metric / Parameter | Value | Implementation Detail |
| :--- | :--- | :--- |
| **Held-Out Test Accuracy** | **`85–95%`** (`TARGET_ACC = 0.90`) | Evaluated on unaugmented `15%` stratified test split across 16 signs |
| **Input Feature Vector** | **`126-D`** `float32` | `2 hands × 21 keypoints × 3 (x, y, z)` — `Right [0..62]` + `Left [63..125]` (zero-padded if 1 hand) |
| **Classifier Topology** | **5-Layer DNN** | `512 → 256 → 128 → 64 → 16 Softmax` with `BatchNormalization` & progressive `Dropout` |
| **Inference Stabilization** | `WARMUP_F=20`, `STABILITY=6` | Dummy zero-vector warmup + `CONF ≥ 0.72` gate + `6` consecutive frames + `1.5s` cooldown |
| **Speech Synthesis & STT** | **`148 WPM`** / **`16 kHz`** | Thread-safe per-call `pyttsx3` offline TTS + `16 kHz` mono PCM WAV `SpeechRecognition` |

---

## Architecture & Key Capabilities

### 1. Sign → Sentence → Speech Pipeline (`app_final.py`)
- **126-Feature Hand Landmark Extraction:** MediaPipe Hands tracks up to 2 hands (`2 × 21 × 3 = 126` `x, y, z` coordinates) per frame with `min_detection_confidence=0.70` and `min_tracking_confidence=0.60`.
- **Inference Stabilization:**
  - **20-frame warmup window** (`WARMUP_F = 20`) plus dummy startup inference (`mdl.predict(np.zeros((1, 126)))`) to prevent cold-start frame misclassifications.
  - **6-frame stability filter** (`STABILITY = 6`) requiring consecutive consistent predictions above `0.72` confidence and a `1.5s` cooldown before locking a word into the 3-word buffer (`MAX_W = 3`).
- **Sentence Builder & Offline TTS:** Maps recognized 2–3 word sign sequences into natural English sentences (10 curated `_SENT_MAP` templates + smart interrogative/declarative fallback in `build_sentence()`) and speaks them aloud via `pyttsx3` (`148` WPM, Windows COM-safe per-call thread initialization).

| 3-Sign Tuple (`_SENT_MAP`) | Synthesized Spoken Output |
| :--- | :--- |
| `("accident", "now", "help")` | *"There is an accident, help now!"* |
| `("breathe", "help", "now")` | *"I can't breathe, help me now!"* |
| `("can", "help", "now")` | *"Can someone help me now?"* |
| `("we", "drink", "now")` | *"We want to drink now."* |
| `("go", "store", "now")` | *"Let's go to the store now."* |
| `("mother", "help", "now")` | *"Mother, please help me now."* |
| `("family", "support", "now")` | *"I need my family's support now."* |
| `("lonely", "help", "now")` | *"I feel lonely, please help me."* |
| `("who", "can", "help")` | *"Who can help me?"* |
| `("what", "wrong", "now")` | *"What is wrong right now?"* |

### 2. Voice → Text Pipeline (`app_final.py`)
- Captures `16 kHz` mono PCM audio using `sounddevice` + `scipy.io.wavfile` and transcribes speech via `SpeechRecognition` (`recognize_google`) for natural two-way conversation.

### 3. Interactive 16-Sign Visual Guide (`app_final.py`)
- Built-in visual reference tab covering all **16 supported signs** (`labels.py` & `SIGN_GUIDE`):
  `accident`, `breathe`, `can`, `drink`, `family`, `go`, `help`, `lonely`, `mother`, `now`, `store`, `support`, `we`, `what`, `who`, `wrong`.

---

## Model & Training Pipeline (`train_model.py`, `build_final.py`, `extract_from_videos.py`)

- **Video Landmark Extraction (`extract_from_videos.py`):** Samples up to `60` evenly-spaced frames per video (`80` frames with horizontal flip & brightness/contrast variants in `build_final.py`) into `data/dataset_2hand.csv` (`R_x_0..L_z_20` + `label`).
- **Leakage-Free Stratified Split:** Performs an `85 / 15` stratified split (`train_test_split(test_size=0.15, stratify=y_enc, random_state=42)`) **before** any resampling or augmentation so test samples remain strictly unseen.
- **Dataset Balancing & Augmentation (Training Split Only):** Minority-class upsampling (`sklearn.utils.resample`) plus `6×` Gaussian noise jitter (`σ = 0.005` in `train_model.py`), and geometric scaling (`0.80–1.20×`), spatial translation (`±0.10`), `±20°` wrist-centered rotation, and partial landmark dropout in `build_final.py`.
- **5-Layer Dense Neural Network (TensorFlow / Keras):**
  - `Dense(512, ReLU)` → `BatchNormalization` → `Dropout(0.40)`
  - `Dense(256, ReLU)` → `BatchNormalization` → `Dropout(0.35)`
  - `Dense(128, ReLU)` → `BatchNormalization` → `Dropout(0.30)`
  - `Dense(64, ReLU)` → `Dropout(0.20)`
  - `Dense(16, Softmax)` output layer (`sign_model.h5`)
- **Training Configuration:** `Adam(learning_rate=0.001)`, `categorical_crossentropy` loss, `batch_size=64`, up to `200` epochs with `EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6)`.

---

## Tech Stack

- **Computer Vision & Deep Learning:** TensorFlow / Keras, MediaPipe Hands, OpenCV, scikit-learn, NumPy, pandas
- **Audio & Speech:** `pyttsx3` (offline TTS @ `148 WPM`), `SpeechRecognition`, `sounddevice` (`16 kHz` capture), `SciPy`
- **Interfaces & Deployment:** Streamlit (`app_final.py`), FastAPI (`Deaf-Connect-AI-FastAPI`), Browser Studio on Vercel ([deaf-connect-ai-website.vercel.app](https://deaf-connect-ai-website.vercel.app/))

---

## Repository Structure

```text
Deaf-Connect/
├── app_final.py               # Production Streamlit app (Sign -> Voice, Voice -> Text, Sign Guide)
├── app.py                     # Initial Streamlit application script
├── train_model.py             # Leakage-free 5-layer DNN training script (outputs model/sign_model.h5)
├── build_final.py             # Multi-video 2-hand extraction + geometric augmentation + training
├── build_dataset_and_train.py # Unified dataset construction and training pipeline
├── extract_from_videos.py     # Video frame-to-126D landmark CSV extraction helper
├── labels.py                  # Canonical 16 sign class definitions
├── label_encoder.pkl          # Fitted scikit-learn LabelEncoder
├── sign_model.h5              # Pre-trained 5-layer Keras model weights
└── requirements.txt           # Python dependencies
```

---

## Quick Start (Local Setup & Run)

```bash
git clone https://github.com/AhmedAI-Engineer/Deaf-Connect.git
cd Deaf-Connect
pip install -r requirements.txt
streamlit run app_final.py
```

`app_final.py` automatically loads `./model/sign_model.h5` or falls back to `./sign_model.h5` in the repository root—no manual file copying is required. (Optionally run `python train_model.py` to retrain `model/sign_model.h5` from `data/dataset_filtered.csv`.)

> **Headless / Cloud Limitation Note:** `app_final.py` relies on `cv2.VideoCapture` (local webcam) and `sounddevice` (local microphone), which require direct hardware access and do not work in headless or cloud server environments. For browser-based and cloud web usage, open the live [Deaf-Connect-AI-Website](https://deaf-connect-ai-website.vercel.app/) showcase & studio (optionally paired with a local or cloud [Deaf-Connect-AI-FastAPI](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI) server on `http://localhost:8000`).
