"""
Deaf Connect AI — Final Production App
=======================================
Run:  streamlit run app_final.py

FIXES:
  FIX 1 — Model confusion: warmup frames + higher stability + confidence reset
  FIX 2 — Sign Guide tab: user learns exactly how to do each sign
  FIX 3 — Voice->Text now speaks aloud (Windows-safe pyttsx3 per thread)
"""

import os, time, threading, tempfile
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
import pyttsx3
import sounddevice as sd
import scipy.io.wavfile as wavfile
import speech_recognition as sr
from tensorflow.keras.models import load_model

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deaf Connect AI", page_icon="🤟",
    layout="wide", initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""<style>
html,body,.stApp{background:#0d0f18;color:#e0e0f0;}
.dc-header{background:linear-gradient(135deg,#12152a 0%,#1a1f3a 60%,#0e2a4a 100%);
  border:1px solid #2a3060;border-radius:18px;padding:2rem 2.5rem 1.6rem;
  text-align:center;margin-bottom:1.4rem;}
.dc-header h1{font-size:2.6rem;color:#fff;margin:0 0 .3rem;letter-spacing:1px;}
.dc-header p{color:#8090b0;font-size:.95rem;margin:0;}
.sent-panel{background:linear-gradient(135deg,#12152a,#1a2040);
  border:2px solid #e94560;border-radius:16px;padding:1.4rem 1.8rem;
  min-height:88px;display:flex;align-items:center;justify-content:center;margin-bottom:.8rem;}
.sent-text{color:#fff;font-size:1.5rem;font-weight:700;text-align:center;}
.sent-empty{color:#3a4060;font-size:1rem;font-style:italic;}
.word-strip{background:#12152a;border:1px solid #2a3060;border-radius:12px;
  padding:.75rem 1rem;display:flex;flex-wrap:wrap;gap:8px;align-items:center;
  min-height:52px;margin-bottom:.8rem;}
.wpill{background:#e94560;color:#fff;padding:4px 14px;border-radius:20px;
  font-size:.88rem;font-weight:700;}
.warrow{color:#3a4060;font-size:1.1rem;}
.hist-item{background:#12152a;border-left:3px solid #e94560;
  border-radius:0 8px 8px 0;padding:.5rem 1rem;margin-bottom:6px;
  color:#c0c8e0;font-size:.88rem;}
.mc{background:#12152a;border:1px solid #2a3060;border-radius:12px;
  padding:.9rem;text-align:center;}
.mc-val{color:#e94560;font-size:1.7rem;font-weight:800;}
.mc-lbl{color:#5060a0;font-size:.75rem;margin-top:2px;}
.badge-on{background:#0a2e18;color:#27ae60;border:1px solid #27ae60;
  padding:3px 12px;border-radius:20px;font-size:.8rem;font-weight:700;}
.badge-off{background:#2e0a0a;color:#e74c3c;border:1px solid #e74c3c;
  padding:3px 12px;border-radius:20px;font-size:.8rem;font-weight:700;}
section[data-testid="stSidebar"]{background:#0d0f18 !important;border-right:1px solid #1e2240;}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span{color:#c0c8e0 !important;}
.stButton>button{border-radius:10px !important;font-weight:700 !important;transition:.18s !important;}
.stButton>button:hover{transform:translateY(-2px) !important;}
hr{border-color:#1e2240 !important;}
.speech-box{background:#12152a;border:1px solid #2a3060;border-radius:14px;
  padding:1.2rem 1.4rem;min-height:70px;color:#e0e8ff;font-size:1.15rem;margin-bottom:.8rem;}
.sign-card{background:#12152a;border:1px solid #2a3060;border-radius:14px;
  padding:1rem 1.2rem;margin-bottom:10px;}
.sign-card h4{color:#e94560;margin:0 0 6px;font-size:1rem;}
.sign-card p{color:#9090b0;margin:0;font-size:.85rem;line-height:1.55;}
.warmup-bar{background:#1a1530;border:1px solid #4a3060;border-radius:10px;
  padding:.7rem 1rem;text-align:center;color:#b090e0;font-size:.88rem;margin-bottom:.5rem;}
</style>""", unsafe_allow_html=True)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
_PRIMARY_MODEL  = os.path.join(BASE_DIR, "model", "sign_model.h5")
_FALLBACK_MODEL = os.path.join(BASE_DIR, "sign_model.h5")
MODEL_PATH = (
    _PRIMARY_MODEL if os.path.exists(_PRIMARY_MODEL)
    else (_FALLBACK_MODEL if os.path.exists(_FALLBACK_MODEL) else None)
)

LABELS = [
    "accident","breathe","can","drink",
    "family","go","help","lonely",
    "mother","now","store","support",
    "we","what","who","wrong",
]

# FIX 2 — Sign descriptions so user knows what to do
SIGN_GUIDE = {
    "accident" : ("🚗", "Make two fists facing each other, then knock them together once firmly."),
    "breathe"  : ("🫁", "Place open hand on chest, move it in and out slowly — like breathing."),
    "can"      : ("✊", "Both hands in fists, move them downward firmly at the same time."),
    "drink"    : ("🥤", "Curve hand like holding a cup, tilt it up toward your mouth."),
    "family"   : ("👨👩👧", "Both hands make 'F' shape, touch thumbs together then circle outward."),
    "go"       : ("👉", "Both index fingers point forward, then bend away from body."),
    "help"     : ("🤝", "Place one fist on a flat palm, then lift both hands upward together."),
    "lonely"   : ("😔", "One index finger circles slowly in front of your face."),
    "mother"   : ("👩", "Spread five fingers, touch thumb to chin."),
    "now"      : ("⬇️", "Both bent hands face upward, then drop them down quickly."),
    "store"    : ("🏪", "Both flat hands face down, swing them forward twice."),
    "support"  : ("🫂", "One fist under the other, push the bottom hand upward."),
    "we"       : ("👥", "Index finger touches your right shoulder then your left shoulder."),
    "what"     : ("❓", "Flat hand faces up, shake it side to side slightly."),
    "who"      : ("🫦", "Index finger draws a circle in front of your lips."),
    "wrong"    : ("❌", "Middle finger taps chin once."),
}

_SENT_MAP = {
    ("accident","now","help")  : "There is an accident, help now!",
    ("breathe","help","now")   : "I can't breathe, help me now!",
    ("can","help","now")       : "Can someone help me now?",
    ("we","drink","now")       : "We want to drink now.",
    ("go","store","now")       : "Let's go to the store now.",
    ("mother","help","now")    : "Mother, please help me now.",
    ("family","support","now") : "I need my family's support now.",
    ("lonely","help","now")    : "I feel lonely, please help me.",
    ("who","can","help")       : "Who can help me?",
    ("what","wrong","now")     : "What is wrong right now?",
}

def build_sentence(words):
    key = tuple(w.lower() for w in words)
    if key in _SENT_MAP:
        return _SENT_MAP[key]
    for ln in [3, 2]:
        for i in range(len(key) - ln + 1):
            if key[i:i+ln] in _SENT_MAP:
                return _SENT_MAP[key[i:i+ln]]
    s = " ".join(key).capitalize()
    return s + ("?" if key and key[0] in ("who","what","can") else ".")

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model…")
def load_ai():
    if MODEL_PATH is None or not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found. Checked '{_PRIMARY_MODEL}' and '{_FALLBACK_MODEL}'."
        )
    mdl  = load_model(MODEL_PATH)
    # FIX 1 — warm up: run dummy prediction so first real one is not garbage
    input_size = mdl.input_shape[1]
    mdl.predict(np.zeros((1, input_size), dtype=np.float32), verbose=0)
    mp_h = mp.solutions.hands
    hd   = mp_h.Hands(max_num_hands=2,  # 2 hands
                      min_detection_confidence=0.70,
                      min_tracking_confidence=0.60)
    draw = mp.solutions.drawing_utils
    return mdl, hd, mp_h, draw

try:
    ai_model, hand_det, mp_hands, mp_draw = load_ai()
    MODEL_OK = True
except Exception as _e:
    MODEL_OK   = False
    _model_err = str(_e)

# ── FIX 3 — TTS: fresh engine per call (Windows COM-safe) ────────────────────
def speak(text: str):
    def _run():
        try:
            eng = pyttsx3.init()
            eng.setProperty("rate", 148)
            eng.setProperty("volume", 1.0)
            eng.say(text)
            eng.runAndWait()
            eng.stop()
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()

# ── SPEECH RECOGNITION ────────────────────────────────────────────────────────
def record_and_recognise(duration=5):
    tmp = None
    try:
        fs    = 16000
        audio = sd.rec(int(duration*fs), samplerate=fs, channels=1, dtype="int16")
        sd.wait()
        tmp = os.path.join(tempfile.gettempdir(), "_dc_audio.wav")
        wavfile.write(tmp, fs, audio)
        rec = sr.Recognizer()
        with sr.AudioFile(tmp) as src:
            data = rec.record(src)
        return rec.recognize_google(data)
    except sr.UnknownValueError:
        return "⚠️ Could not understand speech. Try speaking louder/clearer."
    except sr.RequestError:
        return "⚠️ Google Speech unavailable — check internet."
    except Exception as ex:
        return f"⚠️ Error: {ex}"
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

# ── SESSION STATE ─────────────────────────────────────────────────────────────
for k, v in dict(words=[], sentence="", history=[],
                 total_words=0, total_sent=0,
                 stt_text="", stt_history=[], mode="sign").items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dc-header">
  <h1>🤟 Deaf Connect AI</h1>
  <p>Bridging communication — Sign Language ↔ Voice ↔ Text in real time</p>
</div>""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    mode_sel = st.radio("Mode", [
        "🤟  Sign → Voice",
        "🎤  Voice → Text",
        "📖  Sign Guide",
    ], label_visibility="collapsed")
    if   "Sign →"  in mode_sel: st.session_state.mode = "sign"
    elif "Voice →" in mode_sel: st.session_state.mode = "voice"
    else:                        st.session_state.mode = "guide"

    st.markdown("---")
    st.markdown("### 🎛️ Detection Tuning")
    CONF      = st.slider("Min Confidence",   0.55, 0.95, 0.72, 0.01)
    STABILITY = st.slider("Stability Frames", 3, 12, 6)   # FIX 1: default 6
    COOLDOWN  = st.slider("Cooldown (sec)",   1.0, 3.0, 1.5, 0.5)
    MAX_W     = st.slider("Words / Sentence", 2, 5, 3)
    WARMUP_F  = st.slider("Warmup Frames",    5, 40, 20)  # FIX 1: ignore first N

    st.markdown("---")
    st.markdown("### 📊 Session")
    c1,c2 = st.columns(2)
    c1.markdown(f"<div class='mc'><div class='mc-val'>{st.session_state.total_words}</div>"
                f"<div class='mc-lbl'>Words</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='mc'><div class='mc-val'>{st.session_state.total_sent}</div>"
                f"<div class='mc-lbl'>Sentences</div></div>", unsafe_allow_html=True)

    st.markdown("---")
    if MODEL_OK:
        st.markdown("<span class='badge-on'>● Model Ready</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge-off'>● Model Missing</span>", unsafe_allow_html=True)
        st.caption("Run  python train_model.py  first")

# ── RENDER HELPERS ────────────────────────────────────────────────────────────
def _render_sentence(box):
    if st.session_state.sentence:
        box.markdown(f"<div class='sent-panel'><span class='sent-text'>"
                     f"\"{st.session_state.sentence}\"</span></div>",
                     unsafe_allow_html=True)
    else:
        box.markdown("<div class='sent-panel'><span class='sent-empty'>"
                     "Signs detected here will form a sentence…</span></div>",
                     unsafe_allow_html=True)

def _render_words(box):
    if st.session_state.words:
        pills = "".join(
            f"<span class='wpill'>{w}</span>"
            + ("<span class='warrow'> › </span>" if i < len(st.session_state.words)-1 else "")
            for i,w in enumerate(st.session_state.words))
        box.markdown(f"<div class='word-strip'>{pills}</div>", unsafe_allow_html=True)
    else:
        box.markdown("<div class='word-strip'><span style='color:#3a4060;"
                     "font-style:italic;'>No words yet…</span></div>",
                     unsafe_allow_html=True)

def _render_history(box, items):
    if items:
        box.markdown("".join(f"<div class='hist-item'>{s}</div>"
                             for s in reversed(items[-6:])),
                     unsafe_allow_html=True)
    else:
        box.caption("History will appear here.")

# ══════════════════════════════════════════════════════════════════════════════
#  MODE: SIGN GUIDE   (FIX 2)
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.mode == "guide":
    st.markdown("### 📖 Sign Language Guide")
    st.caption("Learn exactly how to perform each sign before using the camera.")

    st.markdown("#### 🗣️ 10 Supported Sentences")
    sentence_rows = [
        (1,  ["accident","now","help"],  "There is an accident, help now!",  "🚨"),
        (2,  ["breathe","help","now"],   "I can't breathe, help me now!",    "🚨"),
        (3,  ["can","help","now"],       "Can someone help me now?",         "🚨"),
        (4,  ["we","drink","now"],       "We want to drink now.",            "🏠"),
        (5,  ["go","store","now"],       "Let's go to the store now.",       "🏠"),
        (6,  ["mother","help","now"],    "Mother, please help me now.",      "👨👩👧"),
        (7,  ["family","support","now"], "I need my family's support now.",  "👨👩👧"),
        (8,  ["lonely","help","now"],    "I feel lonely, please help me.",   "💬"),
        (9,  ["who","can","help"],       "Who can help me?",                 "💬"),
        (10, ["what","wrong","now"],     "What is wrong right now?",         "💬"),
    ]
    for num, signs, sentence, icon in sentence_rows:
        pills = " → ".join([f"`{s}`" for s in signs])
        st.markdown(f"**{icon} {num}.** {pills} &nbsp;→&nbsp; *\"{sentence}\"*",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🤲 How to Perform Each Sign")
    cols = st.columns(2)
    for i, label in enumerate(LABELS):
        emoji, desc = SIGN_GUIDE[label]
        with cols[i % 2]:
            st.markdown(f"<div class='sign-card'>"
                        f"<h4>{emoji} &nbsp; {label.upper()}</h4>"
                        f"<p>{desc}</p></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODE: SIGN DETECTION   (FIX 1)
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.mode == "sign":

    if not MODEL_OK:
        st.error(
            f"❌ Model not found. Checked `{_PRIMARY_MODEL}` and `{_FALLBACK_MODEL}`. "
            f"Details: {_model_err}"
        )
        st.info("Place `sign_model.h5` in the repository root or `model/sign_model.h5`, or run `python train_model.py` then restart.")
        st.stop()

    col_cam, col_panel = st.columns([3,2], gap="large")

    with col_panel:
        st.markdown("#### 🗣️ Output Sentence")
        sent_box = st.empty()
        st.markdown("#### 📝 Detected Words")
        word_box = st.empty()
        st.markdown("#### 📜 Sentence History")
        hist_box = st.empty()

    _render_sentence(sent_box)
    _render_words(word_box)
    _render_history(hist_box, st.session_state.history)

    with col_cam:
        st.markdown("#### 📷 Live Camera")
        FRAME_WIN  = st.image([], use_container_width=True)
        warmup_ph  = st.empty()

    st.markdown("")
    b1,b2,b3,b4 = st.columns(4)
    start_btn = b1.button("▶ Start Camera",  use_container_width=True, type="primary")
    sent_btn  = b2.button("✅ Make Sentence", use_container_width=True)
    clear_btn = b3.button("🗑️ Clear",        use_container_width=True)
    b4.button("⏹ Stop", use_container_width=True)

    with st.expander("📋 Sentence Reference  |  💡 Open Sign Guide tab to learn the signs"):
        st.markdown("""
| # | Signs in order | Output sentence |
|:--|:--|:--|
| 1 | `accident` › `now` › `help` | There is an accident, help now! |
| 2 | `breathe` › `help` › `now` | I can't breathe, help me now! |
| 3 | `can` › `help` › `now` | Can someone help me now? |
| 4 | `we` › `drink` › `now` | We want to drink now. |
| 5 | `go` › `store` › `now` | Let's go to the store now. |
| 6 | `mother` › `help` › `now` | Mother, please help me now. |
| 7 | `family` › `support` › `now` | I need my family's support now. |
| 8 | `lonely` › `help` › `now` | I feel lonely, please help me. |
| 9 | `who` › `can` › `help` | Who can help me? |
| 10 | `what` › `wrong` › `now` | What is wrong right now? |
""")

    if clear_btn:
        st.session_state.words    = []
        st.session_state.sentence = ""
        st.rerun()

    if sent_btn and st.session_state.words:
        s = build_sentence(st.session_state.words)
        st.session_state.sentence = s
        st.session_state.history.append(s)
        st.session_state.total_sent += 1
        st.session_state.words = []
        speak(s)
        st.rerun()

    # ── Camera Loop ───────────────────────────────────────────────────────────
    if start_btn:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            st.error("❌ Camera not found.")
            st.stop()

        last_word    = ""
        last_time    = 0.0
        stable_label = ""
        stable_count = 0
        frame_count  = 0
        status_ph    = st.empty()
        status_ph.success("✅ Camera running — show a sign!")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                frame = cv2.flip(frame, 1)
                img   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w  = img.shape[:2]

                # FIX 1 — WARMUP: skip first N frames, model stabilises
                if frame_count <= WARMUP_F:
                    left = WARMUP_F - frame_count + 1
                    cv2.rectangle(img, (0,0), (w,h), (10,10,20), -1)
                    cv2.putText(img, "Warming up…",
                        (w//2-130, h//2-20), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (180,140,255), 3)
                    cv2.putText(img, f"Ready in {left} frames",
                        (w//2-155, h//2+30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (100,80,160), 2)
                    warmup_ph.markdown(
                        f"<div class='warmup-bar'>⏳ Warming up — "
                        f"<b>{left}</b> frames left. Hold still.</div>",
                        unsafe_allow_html=True)
                    FRAME_WIN.image(img, channels="RGB", use_container_width=True)
                    time.sleep(0.03)
                    continue
                else:
                    warmup_ph.empty()

                res = hand_det.process(img)

                if res.multi_hand_landmarks:
                    # ── Draw all detected hands ───────────────────────
                    for hl in res.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            img, hl, mp_hands.HAND_CONNECTIONS,
                            mp_draw.DrawingSpec(color=(233,69,96),   thickness=2, circle_radius=4),
                            mp_draw.DrawingSpec(color=(255,255,255), thickness=1))

                    # ── Build 2-hand feature vector (126 dims) ────────
                    # Slot Right=zeros, Left=zeros — fill what's detected
                    hand_feats = {
                        "Right": np.zeros(63, dtype=np.float32),
                        "Left" : np.zeros(63, dtype=np.float32),
                    }
                    for idx, hl in enumerate(res.multi_hand_landmarks):
                        if idx >= 2:
                            break
                        if res.multi_handedness:
                            side = res.multi_handedness[idx].classification[0].label
                        else:
                            side = "Right" if idx == 0 else "Left"
                        hand_feats[side] = np.array(
                            [[p.x,p.y,p.z] for p in hl.landmark],
                            dtype=np.float32).flatten()

                    # Combine right+left → 126 features
                    features = np.concatenate([
                        hand_feats["Right"], hand_feats["Left"]
                    ]).reshape(1, -1)

                    # Auto-handle old 1-hand model (63) vs new 2-hand (126)
                    input_size = ai_model.input_shape[1]
                    if input_size == 63:
                        features = hand_feats["Right"].reshape(1,-1)  # fallback

                    pred = ai_model.predict(features, verbose=0)
                    cls  = int(np.argmax(pred))
                    conf = float(np.max(pred))
                    lbl  = LABELS[cls]

                    if True:  # always enter (was: for hl in ...)

                        if conf >= CONF:
                            # FIX 1 — reset counter when sign CHANGES
                            if lbl == stable_label:
                                stable_count += 1
                            else:
                                stable_label = lbl
                                stable_count = 1   # must prove itself again

                            now = time.time()
                            if (stable_count >= STABILITY
                                    and lbl != last_word
                                    and (now - last_time) >= COOLDOWN):
                                last_word    = lbl
                                last_time    = now
                                stable_count = 0
                                st.session_state.words.append(lbl)
                                st.session_state.total_words += 1
                                if len(st.session_state.words) >= MAX_W:
                                    s = build_sentence(st.session_state.words)
                                    st.session_state.sentence = s
                                    st.session_state.history.append(s)
                                    st.session_state.total_sent += 1
                                    st.session_state.words = []
                                    speak(s)

                            # Overlay — top bar
                            cv2.rectangle(img, (0,0), (w,82), (13,15,28), -1)
                            cv2.putText(img, lbl.upper(),
                                (12,48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (233,69,96), 3)
                            # FIX 1 — show lock progress bar so user knows when sign is captured
                            lock_pct = min(stable_count/STABILITY, 1.0)
                            lock_bar = int(lock_pct*(w-24))
                            cv2.putText(img,
                                f"Conf:{conf*100:.0f}%   Lock:{stable_count}/{STABILITY}",
                                (12,68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160,170,200), 1)
                            cv2.rectangle(img, (12,72), (w-12,80), (30,35,60), -1)
                            bar_col = (46,204,113) if lock_pct>=1.0 else (233,69,96)
                            cv2.rectangle(img, (12,72), (12+lock_bar,80), bar_col, -1)

                            wtxt = "  ›  ".join(st.session_state.words) or "—"
                            cv2.rectangle(img, (0,h-46), (w,h), (13,15,28), -1)
                            cv2.putText(img, wtxt,
                                (12,h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,220,80), 2)
                        else:
                            # FIX 1 — low conf resets counter so stale sign doesn't sneak in
                            stable_count = 0
                            stable_label = ""
                            cv2.rectangle(img, (0,0), (w,55), (13,15,28), -1)
                            cv2.putText(img, f"Hold sign steady…  {conf*100:.0f}%",
                                (12,36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90,120,200), 2)
                else:
                    stable_count = 0
                    stable_label = ""
                    last_word    = ""
                    cv2.putText(img, "Show your hand to the camera",
                        (12,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60,70,140), 2)

                _render_words(word_box)
                _render_sentence(sent_box)
                _render_history(hist_box, st.session_state.history)
                FRAME_WIN.image(img, channels="RGB", use_container_width=True)
                time.sleep(0.03)
        finally:
            cap.release()
            status_ph.info("Camera stopped.")

# ══════════════════════════════════════════════════════════════════════════════
#  MODE: VOICE → TEXT   (FIX 3)
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("### 🎤 Voice → Text Communication")
    st.caption("Hearing person speaks → text on screen for deaf person → also spoken aloud.")
    st.markdown("---")

    col_a, col_b = st.columns([1,1], gap="large")

    with col_a:
        st.markdown("#### 🎙️ Speak Now")
        dur     = st.slider("Recording duration (seconds)", 3, 15, 5)
        rec_btn = st.button("🔴 Start Recording", use_container_width=True, type="primary")

        stt_status = st.empty()
        stt_result = st.empty()

        if st.session_state.stt_text:
            stt_result.markdown(
                f"<div class='speech-box'>{st.session_state.stt_text}</div>",
                unsafe_allow_html=True)
        else:
            stt_result.markdown(
                "<div class='speech-box' style='color:#3a4060;font-style:italic;'>"
                "Recognised speech will appear here…</div>",
                unsafe_allow_html=True)

        if rec_btn:
            stt_status.warning(f"🎙️ Recording {dur}s — speak clearly now!")
            recognised = record_and_recognise(duration=dur)
            st.session_state.stt_text = recognised
            st.session_state.stt_history.append(recognised)
            stt_result.markdown(
                f"<div class='speech-box'>{recognised}</div>",
                unsafe_allow_html=True)
            if not recognised.startswith("⚠️"):
                stt_status.success("✅ Recognised! Speaking aloud…")
                speak(recognised)          # FIX 3 — actually speaks now
            else:
                stt_status.error(recognised)

        if (st.session_state.stt_text
                and not st.session_state.stt_text.startswith("⚠️")):
            if st.button("🔊 Speak Again", use_container_width=True):
                speak(st.session_state.stt_text)
                st.toast("Speaking…", icon="🔊")

    with col_b:
        st.markdown("#### 📜 Conversation Log")
        if st.button("🗑️ Clear Log", use_container_width=True):
            st.session_state.stt_history = []
            st.session_state.stt_text    = ""
            st.rerun()
        if st.session_state.stt_history:
            for item in reversed(st.session_state.stt_history[-10:]):
                icon = "⚠️" if item.startswith("⚠️") else "🗣️"
                st.markdown(f"<div class='hist-item'>{icon} {item}</div>",
                            unsafe_allow_html=True)
        else:
            st.caption("No conversation recorded yet.")

    st.markdown("---")
    st.info("💡 **How it works:** Hearing person speaks into mic → text displayed "
            "for deaf person to read → app also reads it aloud as confirmation.",
            icon="ℹ️")
