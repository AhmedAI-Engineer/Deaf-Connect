# Deaf Connect AI — Bidirectional Sign Language Communication System

Real-time bidirectional assistive communication platform translating **sign language to spoken audio** and **speech to text** using MediaPipe two-hand landmark tracking, a 5-layer Keras/TensorFlow deep neural network, and Streamlit. Built as the Final Year Project (UET Lahore — Grade A).

- **Live Web Showcase:** [deaf-connect-ai-website.vercel.app](https://deaf-connect-ai-website.vercel.app/)
- **FastAPI Backend Wrapper:** [Deaf-Connect-AI-FastAPI](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI)

---

## Architecture & Key Capabilities

### 1. Sign → Sentence → Speech Pipeline (`app_final.py`)
- **126-Feature Hand Landmark Extraction:** MediaPipe Hands tracks up to 2 hands (`2 × 21 × 3 = 126` `x, y, z` coordinates) per frame with `min_detection_confidence=0.70` and `min_tracking_confidence=0.60`.
- **Inference Stabilization:**
  - **20-frame warmup window** (`WARMUP_F = 20`) plus dummy startup inference to prevent initial frame misclassifications.
  - **6-frame stability filter** (`STABILITY = 6`) requiring consecutive consistent predictions above `0.72` confidence and a `1.5s` cooldown before accepting a word.
- **Sentence Builder & Offline TTS:** Maps recognized 2–3 word sign sequences into natural sentences (10 curated templates + structured fallback) and speaks them aloud via `pyttsx3` (`148` WPM, thread-safe per-call initialization).

### 2. Voice → Text Pipeline (`app_final.py`)
- Captures `16 kHz` mono audio using `sounddevice` + `scipy.io.wavfile` and transcribes speech via `SpeechRecognition` for two-way conversation.

### 3. Interactive Sign Guide (`app_final.py`)
- Built-in visual reference tab covering all **16 supported signs**:
  `accident`, `breathe`, `can`, `drink`, `family`, `go`, `help`, `lonely`, `mother`, `now`, `store`, `support`, `we`, `what`, `who`, `wrong`.

---

## Model & Training Pipeline (`train_model.py`, `build_final.py`)

- **5-Layer Dense Neural Network (TensorFlow / Keras):**
  - `Dense(512, ReLU)` → `BatchNormalization` → `Dropout(0.40)`
  - `Dense(256, ReLU)` → `BatchNormalization` → `Dropout(0.35)`
  - `Dense(128, ReLU)` → `BatchNormalization` → `Dropout(0.30)`
  - `Dense(64, ReLU)` → `Dropout(0.20)`
  - `Dense(16, Softmax)` output layer
- **Training Configuration:** Adam optimizer (`lr=0.001`), categorical cross-entropy loss, `EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True)`, and `ReduceLROnPlateau(patience=8)`.
- **Dataset Balancing & Augmentation:** Minority-class upsampling plus Gaussian noise, scaling (`0.80–1.20×`), spatial translation, `±20°` rotation, and partial landmark dropout (`build_final.py`).

---

## Tech Stack

- **Computer Vision & ML:** TensorFlow / Keras, MediaPipe, OpenCV, scikit-learn, NumPy, pandas
- **Audio & Speech:** `pyttsx3` (offline TTS), `SpeechRecognition`, `sounddevice`, `SciPy`
- **Web Interface:** Streamlit

---

## Repository Structure

```text
Deaf-Connect/
├── app_final.py               # Production Streamlit app (Sign -> Voice, Voice -> Text, Sign Guide)
├── app.py                     # Initial Streamlit application script
├── train_model.py             # 5-layer DNN training script (outputs model/sign_model.h5)
├── build_final.py             # Video landmark extraction + augmentation + model training
├── build_dataset_and_train.py # Dataset construction and training pipeline
├── extract_from_videos.py     # Video frame-to-landmark extraction helper
├── labels.py                  # 16 sign class definitions
├── label_encoder.pkl          # Fitted scikit-learn LabelEncoder
├── sign_model.h5              # Pre-trained Keras model weights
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

> **Headless / Cloud Limitation Note:** `app_final.py` relies on `cv2.VideoCapture` (local webcam) and `sounddevice` (local microphone), which require direct hardware access and do not work in headless or cloud server environments. For browser-based and web deployment usage, use the [Deaf-Connect-AI-FastAPI](https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI) backend together with the [Deaf-Connect-AI-Website](https://deaf-connect-ai-website.vercel.app/) web app.
