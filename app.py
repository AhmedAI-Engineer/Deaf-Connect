"""
Deaf Connect AI  —  Final Production App
=========================================
Run:  streamlit run app_final.py

Layout: Exact match to reference UI
  Left sidebar   — Navigation + History
  Center panel   — Live Camera
  Right panel    — Conversation / Feature tabs
"""

import os, time, threading, tempfile, datetime
import cv2, numpy as np, streamlit as st
import mediapipe as mp, pyttsx3
import sounddevice as sd, scipy.io.wavfile as wavfile
import speech_recognition as sr
from tensorflow.keras.models import load_model

# ══════════════════════════════════════════════════════════════════════════════
#  **PAGE CONFIG**
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Deaf Connect AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
#  **CSS  — exact SignSync layout replica**
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, .stApp { background: #f8f9fa; font-family: 'DM Sans', sans-serif; color: #111; }

/* Hide default streamlit elements */
#MainMenu, footer, header, .stDeployButton { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stSidebar"] { display: none !important; }

/* ── TOP NAVBAR ── */
.dc-navbar {
  position: fixed; top: 0; left: 0; right: 0; z-index: 1000;
  background: #fff; border-bottom: 1px solid #e8e8e8;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 28px; height: 68px;
}
.dc-brand { display: flex; align-items: center; gap: 12px; }
.dc-brand-icon {
  width: 40px; height: 40px; background: #111; border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.2rem;
}
.dc-brand-name { font-size: 1.1rem; font-weight: 700; color: #111; line-height: 1.2; }
.dc-brand-sub  { font-size: .72rem; color: #888; font-weight: 400; }
.dc-nav-right  { display: flex; align-items: center; gap: 16px; }
.dc-status {
  display: flex; align-items: center; gap: 6px;
  font-size: .82rem; color: #333; font-weight: 500;
}
.dc-status-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: #22c55e; animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
.dc-icon-btn {
  width: 36px; height: 36px; border-radius: 50%;
  background: #f3f4f6; border: none; cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; color: #555; transition: .15s;
}
.dc-icon-btn:hover { background: #e5e7eb; }

/* ── MAIN LAYOUT ── */
.dc-layout {
  display: flex; height: 100vh; padding-top: 68px;
}

/* ── LEFT SIDEBAR ── */
.dc-sidebar {
  width: 280px; min-width: 280px; background: #fff;
  border-right: 1px solid #e8e8e8;
  display: flex; flex-direction: column;
  overflow-y: auto; padding: 20px 0;
}
.dc-nav-section { padding: 0 12px; margin-bottom: 8px; }
.dc-nav-item {
  display: flex; align-items: center; gap: 12px;
  padding: 11px 14px; border-radius: 10px;
  cursor: pointer; font-size: .9rem; font-weight: 500;
  color: #555; transition: .15s; margin-bottom: 2px;
  border: none; background: transparent; width: 100%; text-align: left;
}
.dc-nav-item:hover { background: #f3f4f6; color: #111; }
.dc-nav-item.active { background: #f3f4f6; color: #111; font-weight: 600; }
.dc-nav-icon { font-size: 1rem; width: 20px; text-align: center; }

.dc-hist-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 16px 20px 10px; font-size: .78rem;
  font-weight: 600; color: #888; text-transform: uppercase; letter-spacing: .6px;
}
.dc-see-all { font-size: .75rem; color: #111; cursor: pointer; font-weight: 600; text-transform: none; letter-spacing: 0; }
.dc-hist-item {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 20px; cursor: pointer; transition: .12s;
}
.dc-hist-item:hover { background: #f9fafb; }
.dc-hist-icon {
  width: 36px; height: 36px; border-radius: 10px;
  background: #f3f4f6; display: flex; align-items: center;
  justify-content: center; font-size: .95rem; flex-shrink: 0;
}
.dc-hist-body { flex: 1; min-width: 0; }
.dc-hist-title { font-size: .88rem; font-weight: 600; color: #111; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dc-hist-sub   { font-size: .75rem; color: #888; margin-top: 1px; }
.dc-hist-time  { font-size: .72rem; color: #aaa; flex-shrink: 0; }

.dc-clear-btn {
  margin: 12px 16px 0; padding: 11px;
  background: transparent; border: 1px solid #e5e7eb;
  border-radius: 10px; cursor: pointer; font-size: .85rem;
  color: #555; font-weight: 500; display: flex; align-items: center;
  justify-content: center; gap: 8px; transition: .15s; font-family: inherit;
}
.dc-clear-btn:hover { background: #fef2f2; border-color: #fca5a5; color: #dc2626; }

/* ── CENTER PANEL ── */
.dc-center {
  flex: 1; display: flex; flex-direction: column;
  background: #f8f9fa; overflow: hidden;
}
.dc-cam-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 18px 24px 14px; border-bottom: 1px solid #e8e8e8; background: #fff;
}
.dc-cam-title { display: flex; align-items: center; gap: 10px; font-size: 1rem; font-weight: 600; color: #111; }
.dc-cam-title-icon { font-size: 1rem; color: #555; }
.dc-flip-btn {
  display: flex; align-items: center; gap: 7px; padding: 8px 16px;
  border: 1px solid #e5e7eb; border-radius: 8px; background: #fff;
  font-size: .83rem; font-weight: 500; color: #333; cursor: pointer;
  transition: .15s; font-family: inherit;
}
.dc-flip-btn:hover { background: #f3f4f6; }
.dc-cam-body {
  flex: 1; display: flex; align-items: center; justify-content: center;
  padding: 20px; position: relative;
}
.dc-cam-ready {
  width: 100%; max-width: 580px; height: 420px;
  border: 2px solid #e8e8e8; border-radius: 16px; background: #fff;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  position: relative;
}
.dc-cam-corner {
  position: absolute; width: 28px; height: 28px;
  border-color: #222; border-style: solid; border-width: 0;
}
.dc-cam-corner.tl { top: 12px; left: 12px; border-top-width: 2.5px; border-left-width: 2.5px; border-radius: 4px 0 0 0; }
.dc-cam-corner.tr { top: 12px; right: 12px; border-top-width: 2.5px; border-right-width: 2.5px; border-radius: 0 4px 0 0; }
.dc-cam-corner.bl { bottom: 12px; left: 12px; border-bottom-width: 2.5px; border-left-width: 2.5px; border-radius: 0 0 0 4px; }
.dc-cam-corner.br { bottom: 12px; right: 12px; border-bottom-width: 2.5px; border-right-width: 2.5px; border-radius: 0 0 4px 0; }
.dc-hand-circle {
  width: 100px; height: 100px; border-radius: 50%;
  border: 2px solid #e5e7eb; background: #f9fafb;
  display: flex; align-items: center; justify-content: center;
  font-size: 2.5rem; margin-bottom: 20px;
}
.dc-cam-ready-title { font-size: 1.1rem; font-weight: 700; color: #111; margin-bottom: 6px; }
.dc-cam-ready-sub   { font-size: .88rem; color: #888; }

/* ── CAMERA FOOTER ── */
.dc-cam-footer {
  padding: 14px 24px; background: #fff; border-top: 1px solid #e8e8e8;
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
}
.dc-model-status { display: flex; flex-direction: column; gap: 2px; }
.dc-model-label  { font-size: .72rem; color: #888; font-weight: 500; }
.dc-model-val    { font-size: .9rem; font-weight: 700; color: #111; display: flex; align-items: center; gap: 6px; }
.dc-model-dot    { width: 7px; height: 7px; border-radius: 50%; background: #22c55e; }
.dc-model-dot.off{ background: #aaa; }
.dc-stop-btn {
  background: #111; color: #fff; border: none; border-radius: 12px;
  padding: 13px 32px; font-size: .9rem; font-weight: 700;
  cursor: pointer; display: flex; align-items: center; gap: 10px;
  transition: .15s; font-family: inherit; min-width: 180px; justify-content: center;
}
.dc-stop-btn:hover { background: #333; }
.dc-stop-btn.start { background: #111; }
.dc-conf-section { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; }
.dc-conf-label   { font-size: .72rem; color: #888; font-weight: 500; }
.dc-conf-val     { font-size: .9rem; font-weight: 700; color: #111; }

/* Word detected overlay badge */
.dc-word-badge {
  position: absolute; top: 18px; left: 50%; transform: translateX(-50%);
  background: #111; color: #fff; padding: 6px 20px; border-radius: 20px;
  font-size: .88rem; font-weight: 700; letter-spacing: .3px;
  display: flex; align-items: center; gap: 8px;
}
.dc-sentence-banner {
  position: absolute; bottom: 18px; left: 16px; right: 16px;
  background: rgba(17,17,17,.92); color: #fff; padding: 10px 18px;
  border-radius: 12px; font-size: .95rem; font-weight: 600;
  text-align: center;
}

/* ── RIGHT PANEL ── */
.dc-right {
  width: 320px; min-width: 320px; background: #fff;
  border-left: 1px solid #e8e8e8;
  display: flex; flex-direction: column; overflow: hidden;
}
.dc-right-header {
  padding: 18px 20px 14px;
  border-bottom: 1px solid #e8e8e8;
  display: flex; align-items: center; justify-content: space-between;
}
.dc-right-title { font-size: 1rem; font-weight: 700; color: #111; display: flex; align-items: center; gap: 8px; }
.dc-clear-link  { font-size: .8rem; color: #888; cursor: pointer; display: flex; align-items: center; gap: 4px; font-weight: 500; }
.dc-clear-link:hover { color: #dc2626; }

/* Tab bar */
.dc-tabs {
  display: flex; border-bottom: 1px solid #e8e8e8;
  padding: 0 16px; gap: 4px;
}
.dc-tab {
  padding: 10px 14px; font-size: .82rem; font-weight: 600;
  color: #888; cursor: pointer; border-bottom: 2px solid transparent;
  transition: .12s; white-space: nowrap;
}
.dc-tab.active { color: #111; border-bottom-color: #111; }
.dc-tab:hover  { color: #333; }

/* Conversation messages */
.dc-conv-body { flex: 1; overflow-y: auto; padding: 16px; }
.dc-msg {
  background: #f3f4f6; border-radius: 12px; padding: 12px 14px;
  margin-bottom: 12px;
}
.dc-msg-text { font-size: .9rem; color: #111; line-height: 1.5; font-weight: 500; }
.dc-msg-meta { display: flex; align-items: center; justify-content: space-between; margin-top: 6px; }
.dc-msg-time { font-size: .72rem; color: #aaa; }
.dc-msg-type { font-size: .72rem; color: #888; font-weight: 500; }
.dc-msg.sign  { background: #f9fafb; border: 1px solid #e5e7eb; }
.dc-msg.voice { background: #f3f4f6; }
.dc-msg-icon  { font-size: 1rem; margin-bottom: 4px; }

/* Right panel input */
.dc-input-area {
  border-top: 1px solid #e8e8e8; padding: 14px 16px; background: #fff;
}
.dc-input-row {
  display: flex; align-items: center; gap: 10px;
  background: #f3f4f6; border-radius: 12px; padding: 10px 14px;
  margin-bottom: 10px;
}
.dc-input-placeholder { flex: 1; font-size: .88rem; color: #aaa; font-family: inherit; }
.dc-send-btn {
  width: 36px; height: 36px; background: #111; border: none;
  border-radius: 50%; cursor: pointer; color: #fff;
  display: flex; align-items: center; justify-content: center;
  font-size: .9rem; flex-shrink: 0; transition: .15s;
}
.dc-send-btn:hover { background: #333; }
.dc-speak-btn {
  display: flex; align-items: center; justify-content: center; gap: 8px;
  width: 100%; padding: 10px; border: 1px solid #e5e7eb; border-radius: 10px;
  background: #fff; font-size: .85rem; color: #555; font-weight: 500;
  cursor: pointer; transition: .15s; font-family: inherit;
}
.dc-speak-btn:hover { background: #f3f4f6; color: #111; }

/* Sign guide cards */
.sg-card {
  background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 12px;
  padding: 14px 16px; margin-bottom: 10px; cursor: pointer; transition: .15s;
}
.sg-card:hover { border-color: #111; }
.sg-card-top { display: flex; align-items: center; gap: 10px; }
.sg-emoji    { font-size: 1.4rem; }
.sg-label    { font-size: .9rem; font-weight: 700; color: #111; text-transform: uppercase; letter-spacing: .4px; }
.sg-short    { font-size: .78rem; color: #888; margin-top: 1px; }
.sg-steps    { margin-top: 10px; padding-top: 10px; border-top: 1px solid #e5e7eb; }
.sg-step     { display: flex; gap: 8px; font-size: .82rem; color: #555; margin-bottom: 5px; line-height: 1.5; }
.sg-num      { background: #111; color: #fff; border-radius: 50%; width: 18px; height: 18px;
               display: flex; align-items: center; justify-content: center;
               font-size: .66rem; font-weight: 700; flex-shrink: 0; margin-top: 1px; }
.sg-tip      { font-size: .75rem; color: #aaa; font-style: italic; margin-top: 6px; }

/* Translations tab */
.tr-row { display: flex; align-items: flex-start; gap: 12px; padding: 12px 0; border-bottom: 1px solid #f3f4f6; }
.tr-row:last-child { border-bottom: none; }
.tr-num  { font-size: .78rem; font-weight: 700; color: #888; min-width: 20px; padding-top: 2px; }
.tr-pills { display: flex; gap: 5px; flex-wrap: wrap; flex: 1; }
.tr-pill  { background: #111; color: #fff; padding: 3px 10px; border-radius: 20px; font-size: .75rem; font-weight: 600; }
.tr-arrow { color: #ccc; font-size: .8rem; padding-top: 3px; }
.tr-sent  { font-size: .82rem; color: #555; font-style: italic; padding-top: 3px; }

/* Settings tab */
.st-row { padding: 12px 0; border-bottom: 1px solid #f3f4f6; }
.st-row:last-child { border-bottom: none; }
.st-label { font-size: .82rem; font-weight: 600; color: #111; margin-bottom: 3px; }
.st-desc  { font-size: .75rem; color: #888; }
.st-val   { font-size: .82rem; color: #555; font-weight: 500; float: right; }

/* Status bar */
.status-bar {
  background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px;
  padding: 6px 14px; font-size: .8rem; color: #15803d; font-weight: 600;
  display: flex; align-items: center; gap: 6px; margin-bottom: 10px;
}
.status-bar.warn { background: #fef9c3; border-color: #fde047; color: #a16207; }
.status-bar.err  { background: #fef2f2; border-color: #fca5a5; color: #dc2626; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #e5e7eb; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  **CONSTANTS**
# ══════════════════════════════════════════════════════════════════════════════
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "sign_model.h5")
VIDEOS_DIR = os.path.join(BASE_DIR, "dataset")

try:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "labels", os.path.join(BASE_DIR, "labels.py"))
    _lm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_lm)
    LABELS = _lm.labels
except Exception:
    LABELS = ["accident","breathe","can","drink","family","go","help","lonely",
              "mother","now","store","support","we","what","who","wrong"]

SIGN_DATA = {
    "accident":("🚗","Two fists knock together",[
        "Both fists face each other at chest level.",
        "Knock them together once — like two cars colliding.",
        "Both hands move simultaneously."],"Same height, simultaneous knock."),
    "breathe":("🫁","Open hand moves on chest",[
        "Place open hand flat on chest, fingers together.",
        "Move hand outward slowly, then back in.",
        "Repeat 2–3 times smoothly."],"Hand stays close to chest throughout."),
    "can":("✊","Both fists push down",[
        "Both hands in fists, palms facing down at chest.",
        "Move both fists downward firmly at the same time.",
        "Short definite motion — not a long sweep."],"Both hands move together."),
    "drink":("🥤","Mime drinking from a cup",[
        "Curve dominant hand into a C-shape like holding a cup.",
        "Bring C-hand up toward your mouth.",
        "Tilt hand slightly as if drinking."],"Natural mimicking sign."),
    "family":("👨‍👩‍👧","F-hands circle outward",[
        "F-handshape on both hands (index+thumb touching).",
        "Start with thumbs touching, then circle outward.",
        "End with pinky edges meeting in front."],"Circle represents family unit."),
    "go":("👉","Both index fingers bend forward",[
        "Point both index fingers forward at chest.",
        "Bend both fingers forward/downward simultaneously.",
        "Quick definite double bend away from body."],"Both hands move exactly together."),
    "help":("🤝","Fist lifted on flat palm",[
        "Make a thumbs-up fist with dominant hand.",
        "Place fist on non-dominant open flat palm.",
        "Lift both hands upward together."],"Flat hand supports from underneath."),
    "lonely":("😔","Index finger circles face",[
        "Extend only dominant index finger.",
        "Hold in front of face at mouth level.",
        "Slow circle in front of face — one full rotation."],"Circular motion = isolation."),
    "mother":("👩","Thumb touches chin",[
        "Spread all five fingers of dominant hand wide.",
        "Touch thumb to chin, fingers fanned upward.",
        "Hold — no movement needed."],"Female signs in ASL are at chin."),
    "now":("⬇️","Bent hands drop quickly",[
        "Both hands bent at wrist, palms up.",
        "Drop both bent hands downward quickly.",
        "Short sharp drop — conveys immediacy."],"Sharp drop = right now."),
    "store":("🏪","Flat hands swing forward twice",[
        "Both flat hands out, palms down.",
        "Swing forward and slightly down.",
        "Repeat — two swings total."],"Double swing is essential."),
    "support":("🫂","One fist pushes other up",[
        "Non-dominant hand makes a fist.",
        "Dominant fist goes underneath.",
        "Push upward with bottom hand."],"Bottom hand supports from below."),
    "we":("👥","Index touches both shoulders",[
        "Extend dominant index finger.",
        "Touch dominant-side shoulder first.",
        "Swing across to other shoulder."],"Simple shoulder-to-shoulder arc."),
    "what":("❓","Flat hand shakes side to side",[
        "Dominant hand flat, palm facing up.",
        "Shake hand side to side gently.",
        "Motion in the wrist, not whole arm."],"Confused palm-up shake = what?"),
    "who":("🫦","Index finger circles lips",[
        "Extend dominant index finger.",
        "Hold near lips, not touching.",
        "Draw small circle in front of lips."],"Always near the mouth."),
    "wrong":("❌","Middle finger taps chin",[
        "Extend dominant middle finger.",
        "Tap chin once with the knuckle.",
        "Single firm tap only."],"One tap = incorrect/wrong."),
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
    if key in _SENT_MAP: return _SENT_MAP[key]
    for ln in [3,2]:
        for i in range(len(key)-ln+1):
            if key[i:i+ln] in _SENT_MAP: return _SENT_MAP[key[i:i+ln]]
    s = " ".join(key).capitalize()
    return s + ("?" if key and key[0] in ("who","what","can") else ".")

def now_str():
    return datetime.datetime.now().strftime("%I:%M %p")

# ══════════════════════════════════════════════════════════════════════════════
#  **LOAD MODEL**
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_ai():
    mdl     = load_model(MODEL_PATH)
    in_size = mdl.input_shape[1]
    mdl.predict(np.zeros((1,in_size),np.float32), verbose=0)
    mph  = mp.solutions.hands
    hd   = mph.Hands(max_num_hands=2,
                     min_detection_confidence=0.65,
                     min_tracking_confidence=0.55)
    draw = mp.solutions.drawing_utils
    return mdl, hd, mph, draw, in_size

try:
    ai_model,hand_det,mp_hands,mp_draw,MODEL_IN = load_ai()
    MODEL_OK = True
except Exception as _e:
    MODEL_OK = False

# ── TTS ───────────────────────────────────────────────────────────────────────
def speak(text):
    def _r():
        try:
            e = pyttsx3.init()
            e.setProperty("rate",148); e.setProperty("volume",1.0)
            e.say(text); e.runAndWait(); e.stop()
        except: pass
    threading.Thread(target=_r, daemon=True).start()

# ── STT ───────────────────────────────────────────────────────────────────────
def record_recognise(dur=5):
    try:
        fs = 16000
        a  = sd.rec(int(dur*fs),samplerate=fs,channels=1,dtype="int16")
        sd.wait()
        tmp = os.path.join(tempfile.gettempdir(),"_dc.wav")
        wavfile.write(tmp,fs,a)
        rec = sr.Recognizer()
        with sr.AudioFile(tmp) as src: data = rec.record(src)
        return rec.recognize_google(data)
    except sr.UnknownValueError: return "⚠️ Could not understand speech."
    except sr.RequestError:      return "⚠️ Google Speech unavailable."
    except Exception as ex:      return f"⚠️ {ex}"

def get_label_video(label):
    ldir = os.path.join(VIDEOS_DIR, label)
    if not os.path.isdir(ldir): return None
    for f in sorted(os.listdir(ldir)):
        if f.lower().endswith(".mp4"):
            return os.path.join(ldir, f)
    return None

# ══════════════════════════════════════════════════════════════════════════════
#  **SESSION STATE**
# ══════════════════════════════════════════════════════════════════════════════
defs = dict(
    nav="dashboard", right_tab="conversation",
    conv_msgs=[],    # list of {text, type, time}  type=sign|voice
    words=[], sentence="",
    total_words=0, total_sent=0,
    stt_text="", stt_history=[],
    cam_running=False,
    conf_val=0.0, cur_label="",
    history=[],  # [{text,type,time}]
    conf_thresh=0.68, stability=6, cooldown=1.5, max_w=3, warmup=20,
)
for k,v in defs.items():
    if k not in st.session_state: st.session_state[k] = v

S = st.session_state

# ══════════════════════════════════════════════════════════════════════════════
#  **NAVBAR**
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="dc-navbar">
  <div class="dc-brand">
    <div class="dc-brand-icon">🤟</div>
    <div>
      <div class="dc-brand-name">Deaf Connect AI</div>
      <div class="dc-brand-sub">Live Sign Language Communication</div>
            <div style="
font-size:.68rem;
color:#22c55e;
font-weight:600;
margin-top:2px;
letter-spacing:.3px;">
● AI Powered • Real-Time Translation • Voice + Sign Detection
</div>
    </div>
  </div>
  <div class="dc-nav-right">
    <div class="dc-status">
      <div class="dc-status-dot"></div>
      System Online
    </div>
    <button class="dc-icon-btn">☀️</button>
    <button class="dc-icon-btn">👤</button>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  **MAIN LAYOUT  — 3 columns**
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div style='margin-top:70px;'></div>", unsafe_allow_html=True)
sidebar_col, center_col, right_col = st.columns([1, 2.8, 1.1], gap="small")

# ══════════════════════════════════════════════════════════════════════════════
#  **LEFT SIDEBAR**
# ══════════════════════════════════════════════════════════════════════════════
with sidebar_col:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    nav_items = [
        ("dashboard",       "🏠", "Dashboard"),
        ("live",            "📹", "Live Communication"),
        ("translations",    "🔄", "Translations"),
        ("history_tab",     "🕐", "History"),
        ("settings_tab",    "⚙️", "Settings"),
    ]
    for key, icon, label in nav_items:
        active = "active" if S.nav == key else ""
        if st.button(f"{icon}  {label}", key=f"nav_{key}",
                     use_container_width=True):
            S.nav = key
            st.rerun()

    # History section
    st.markdown("""
    <div class="dc-hist-header">
      <span>History</span>
      <span class="dc-see-all">See all</span>
    </div>""", unsafe_allow_html=True)

    if S.history:
        for item in reversed(S.history[-6:]):
            icon = "🤟" if item["type"] == "sign" else "💬"
            type_label = "Sign → Voice" if item["type"] == "sign" else "Voice → Text"
            st.markdown(f"""
            <div class="dc-hist-item">
              <div class="dc-hist-icon">{icon}</div>
              <div class="dc-hist-body">
                <div class="dc-hist-title">{item['text'][:22]}{'…' if len(item['text'])>22 else ''}</div>
                <div class="dc-hist-sub">{type_label}</div>
              </div>
              <div class="dc-hist-time">{item['time']}</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("<div style='padding:10px 20px;font-size:.82rem;color:#aaa;'>No history yet</div>",
                    unsafe_allow_html=True)

    if st.button("🗑️  Clear History", key="clear_hist",
                 use_container_width=True):
        S.history = []; S.conv_msgs = []
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  **CENTER — CAMERA PANEL**
# ══════════════════════════════════════════════════════════════════════════════
with center_col:
    # Camera header
    col_title, col_flip = st.columns([3,1])
    with col_title:
        st.markdown("### 📹 Live Camera")
    with col_flip:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        flip_btn = st.button("🔄 Flip Camera", use_container_width=True)

    # ── Camera feed / ready state ─────────────────────────────────────────────
    cam_placeholder = st.empty()

    if not S.cam_running:
        cam_placeholder.markdown("""
        <div class="dc-cam-ready">
          <div class="dc-cam-corner tl"></div>
          <div class="dc-cam-corner tr"></div>
          <div class="dc-cam-corner bl"></div>
          <div class="dc-cam-corner br"></div>
          <div class="dc-hand-circle">🤚</div>
          <div class="dc-cam-ready-title">Camera is ready</div>
          <div class="dc-cam-ready-sub">Show your sign to start</div>
        </div>""", unsafe_allow_html=True)

    # Word strip
    word_ph = st.empty()
    if S.words:
        pills = "  ›  ".join([f"<b>{w}</b>" for w in S.words])
        word_ph.markdown(f"<div style='background:#f3f4f6;border-radius:10px;padding:9px 14px;"
                         f"font-size:.88rem;color:#111;margin:6px 0;'>📝 {pills}</div>",
                         unsafe_allow_html=True)

    # Sentence output
    sent_ph = st.empty()
    if S.sentence:
        sent_ph.markdown(f"<div style='background:#111;color:#fff;border-radius:12px;"
                         f"padding:12px 18px;font-size:1rem;font-weight:600;"
                         f"text-align:center;margin:6px 0;'>🗣️ {S.sentence}</div>",
                         unsafe_allow_html=True)

    # Status bar
    status_ph = st.empty()

    # ── Footer controls ───────────────────────────────────────────────────────
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns([1.2, 1.8, 1.2])
    with fc1:
        st.markdown(f"""
        <div class="dc-model-status">
          <div class="dc-model-label">Model Status</div>
          <div class="dc-model-val">
            <div class="dc-model-dot {'off' if not MODEL_OK else ''}"></div>
            {'Ready' if MODEL_OK else 'Missing'}
          </div>
        </div>""", unsafe_allow_html=True)
    with fc2:
        if not S.cam_running:
            start_btn = st.button("▶  Start Camera", use_container_width=True,
                                  type="primary", key="start_cam")
        else:
            start_btn = False
            stop_btn  = st.button("⏹  Stop Camera", use_container_width=True,
                                  key="stop_cam")
            if stop_btn:
                S.cam_running = False
                st.rerun()
    with fc3:
        conf_display = f"{S.conf_val*100:.0f}%" if S.cam_running else "-- %"
        st.markdown(f"""
        <div class="dc-conf-section">
          <div class="dc-conf-label">Confidence</div>
          <div class="dc-conf-val">{conf_display}</div>
        </div>""", unsafe_allow_html=True)

    # Clear words button
    cc1, cc2 = st.columns(2)
    with cc1:
        if st.button("🗑️ Clear Words", use_container_width=True):
            S.words=[]; S.sentence=""; st.rerun()
    with cc2:
        if st.button("✅ Make Sentence", use_container_width=True):
            if S.words:
                sent = build_sentence(S.words)
                S.sentence = sent
                S.history.append({"text":sent,"type":"sign","time":now_str()})
                S.conv_msgs.append({"text":sent,"type":"sign","time":now_str()})
                S.total_sent += 1
                S.words = []
                speak(sent)
                st.rerun()

    # ── CAMERA LOOP ───────────────────────────────────────────────────────────
    if "start_btn" in dir() and start_btn and MODEL_OK:
        S.cam_running = True
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            status_ph.markdown("<div class='status-bar err'>❌ Camera not found</div>",
                               unsafe_allow_html=True)
            S.cam_running = False
        else:
            frame_win    = cam_placeholder.empty()
            last_word    = ""
            last_time    = 0.0
            stable_label = ""
            stable_count = 0
            frame_count  = 0

            status_ph.markdown("<div class='status-bar'>✅ Camera running — show a sign!</div>",
                               unsafe_allow_html=True)

            while S.cam_running:
                ret, frame = cap.read()
                if not ret: break

                frame_count += 1
                frame = cv2.flip(frame, 1)
                img   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w  = img.shape[:2]

                # Warmup
                if frame_count <= S.warmup:
                    left = S.warmup - frame_count + 1
                    cv2.rectangle(img,(0,0),(w,h),(248,249,250),-1)
                    cv2.putText(img,"Warming up…",(w//2-100,h//2-15),
                        cv2.FONT_HERSHEY_SIMPLEX,1.0,(17,17,17),2)
                    cv2.putText(img,f"Ready in {left} frames",
                        (w//2-120,h//2+25),cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,(100,100,100),1)
                    prog = int((1-left/S.warmup)*(w-60))
                    cv2.rectangle(img,(30,h-30),(w-30,h-18),(220,220,220),-1)
                    cv2.rectangle(img,(30,h-30),(30+prog,h-18),(17,17,17),-1)
                    frame_win.image(img,channels="RGB",use_container_width=True)
                    time.sleep(0.03)
                    continue

                # Hand detection
                res = hand_det.process(img)

                if res.multi_hand_landmarks:
                    for hl in res.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            img,hl,mp_hands.HAND_CONNECTIONS,
                            mp_draw.DrawingSpec(color=(17,17,17),thickness=2,circle_radius=3),
                            mp_draw.DrawingSpec(color=(100,100,100),thickness=1))

                    slots = {"Right":np.zeros(63,np.float32),
                             "Left" :np.zeros(63,np.float32)}
                    for idx,hl in enumerate(res.multi_hand_landmarks):
                        if idx>=2: break
                        side=(res.multi_handedness[idx].classification[0].label
                              if res.multi_handedness else ("Right" if idx==0 else "Left"))
                        slots[side]=np.array([[p.x,p.y,p.z] for p in hl.landmark],
                                              np.float32).flatten()

                    features = np.concatenate([slots["Right"],slots["Left"]]).reshape(1,-1)
                    if MODEL_IN==63: features=slots["Right"].reshape(1,-1)

                    pred = ai_model.predict(features,verbose=0)
                    cls  = int(np.argmax(pred))
                    conf = float(np.max(pred))
                    lbl  = LABELS[cls] if cls<len(LABELS) else "?"
                    S.conf_val = conf

                    if conf >= S.conf_thresh:
                        if lbl==stable_label: stable_count+=1
                        else: stable_label=lbl; stable_count=1

                        now_t = time.time()
                        if (stable_count>=S.stability
                                and lbl!=last_word
                                and (now_t-last_time)>=S.cooldown):
                            last_word=lbl; last_time=now_t; stable_count=0
                            S.words.append(lbl)
                            S.total_words+=1
                            if len(S.words)>=S.max_w:
                                sent = build_sentence(S.words)
                                S.sentence=sent
                                S.history.append({"text":sent,"type":"sign","time":now_str()})
                                S.conv_msgs.append({"text":sent,"type":"sign","time":now_str()})
                                S.total_sent+=1
                                S.words=[]
                                speak(sent)

                        # Overlay — clean black on white style
                        cv2.rectangle(img,(0,0),(w,72),(255,255,255),-1)
                        cv2.line(img,(0,72),(w,72),(230,230,230),1)
                        cv2.putText(img,lbl.upper(),(12,46),
                            cv2.FONT_HERSHEY_SIMPLEX,1.4,(17,17,17),3)
                        cv2.putText(img,f"Conf:{conf*100:.0f}%  Lock:{stable_count}/{S.stability}",
                            (12,64),cv2.FONT_HERSHEY_SIMPLEX,0.44,(150,150,150),1)
                        lock_pct=min(stable_count/S.stability,1.0)
                        lock_bar=int(lock_pct*(w-24))
                        cv2.rectangle(img,(12,67),(w-12,74),(230,230,230),-1)
                        col_bar=(34,197,94) if lock_pct>=1.0 else (17,17,17)
                        cv2.rectangle(img,(12,67),(12+lock_bar,74),col_bar,-1)
                        wtxt="  ›  ".join(S.words) or "—"
                        cv2.rectangle(img,(0,h-44),(w,h),(255,255,255),-1)
                        cv2.line(img,(0,h-44),(w,h-44),(230,230,230),1)
                        cv2.putText(img,wtxt,(12,h-16),
                            cv2.FONT_HERSHEY_SIMPLEX,0.62,(17,17,17),2)
                        if S.sentence:
                            cv2.putText(img,f"'{S.sentence}'"[:60],(12,h-30),
                                cv2.FONT_HERSHEY_SIMPLEX,0.4,(100,100,100),1)
                    else:
                        stable_count=0; stable_label=""
                        cv2.putText(img,f"Hold sign steady — {conf*100:.0f}%",
                            (12,38),cv2.FONT_HERSHEY_SIMPLEX,0.8,(150,150,150),2)
                else:
                    stable_count=0; stable_label=""; last_word=""
                    cv2.putText(img,"Show your hand to the camera",
                        (12,40),cv2.FONT_HERSHEY_SIMPLEX,0.85,(180,180,180),2)

                # Update UI
                word_ph.markdown(
                    f"<div style='background:#f3f4f6;border-radius:10px;padding:9px 14px;"
                    f"font-size:.88rem;color:#111;margin:4px 0;'>"
                    f"📝 {'  ›  '.join(['<b>'+w+'</b>' for w in S.words]) if S.words else '<i style=color:#aaa>Show signs…</i>'}</div>",
                    unsafe_allow_html=True)
                if S.sentence:
                    sent_ph.markdown(
                        f"<div style='background:#111;color:#fff;border-radius:12px;"
                        f"padding:12px 18px;font-size:1rem;font-weight:600;"
                        f"text-align:center;margin:4px 0;'>🗣️ {S.sentence}</div>",
                        unsafe_allow_html=True)

                frame_win.image(img,channels="RGB",use_container_width=True)
                time.sleep(0.03)

            cap.release()
            S.cam_running=False
            status_ph.markdown("<div class='status-bar warn'>⏸ Camera stopped</div>",
                               unsafe_allow_html=True)

    elif not MODEL_OK:
        status_ph.markdown("<div class='status-bar err'>❌ Model missing — run python build_final.py first</div>",
                           unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  **RIGHT PANEL**
# ══════════════════════════════════════════════════════════════════════════════
with right_col:
    # Tab bar
    tabs = [
        ("conversation","💬 Conversation"),
        ("sign_guide",  "🤲 Sign Guide"),
        ("translations","🔄 Translations"),
        ("voice",       "🎤 Voice"),
        ("settings",    "⚙️ Settings"),
    ]
    tab_cols = st.columns(len(tabs))
    for i,(key,label) in enumerate(tabs):
        with tab_cols[i]:
            if st.button(label.split()[0], key=f"tab_{key}",
                         use_container_width=True):
                S.right_tab = key
                st.rerun()

    st.markdown("---")

    # ── CONVERSATION TAB ──────────────────────────────────────────────────────
    if S.right_tab == "conversation":
        st.markdown("**💬 Conversation**")
        ccol, ccol2 = st.columns([3,1])
        with ccol2:
            if st.button("Clear", key="clr_conv"):
                S.conv_msgs=[]; st.rerun()

        if not S.conv_msgs:
            st.markdown("<div style='padding:20px;text-align:center;color:#aaa;"
                        "font-size:.85rem;'>Start signing or speaking to see conversation</div>",
                        unsafe_allow_html=True)
        else:
            for msg in S.conv_msgs[-10:]:
                icon = "🤟" if msg["type"]=="sign" else "💬"
                type_lbl = "Sign → Voice" if msg["type"]=="sign" else "Voice (You)"
                st.markdown(f"""
                <div class="dc-msg {'sign' if msg['type']=='sign' else 'voice'}">
                  <div class="dc-msg-icon">{icon}</div>
                  <div class="dc-msg-text">{msg['text']}</div>
                  <div class="dc-msg-meta">
                    <span class="dc-msg-time">{msg['time']}</span>
                    <span class="dc-msg-type">{type_lbl}</span>
                  </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown("**🎤 Tap to Speak**")
        dur = st.slider("Duration (sec)", 3, 15, 5, key="voice_dur_conv")
        if st.button("🔴 Record Voice", use_container_width=True, type="primary"):
            with st.spinner(f"Recording {dur}s…"):
                txt = record_recognise(dur)
            if not txt.startswith("⚠️"):
                S.conv_msgs.append({"text":txt,"type":"voice","time":now_str()})
                S.history.append({"text":txt,"type":"voice","time":now_str()})
                S.stt_text = txt
                speak(txt)
                st.success(f"✅ {txt}")
            else:
                st.error(txt)

    # ── SIGN GUIDE TAB ────────────────────────────────────────────────────────
    elif S.right_tab == "sign_guide":
        st.markdown("**🤲 Sign Guide**")
        st.caption("Click any sign to expand instructions + watch reference video")

        for label in LABELS:
            if label not in SIGN_DATA: continue
            emoji, short, steps, tip = SIGN_DATA[label]
            with st.expander(f"{emoji} {label.upper()} — {short}"):
                for j,step in enumerate(steps):
                    st.markdown(f"**{j+1}.** {step}")
                st.caption(f"💡 {tip}")
                vpath = get_label_video(label)
                if vpath and os.path.exists(vpath):
                    st.video(vpath)
                else:
                    st.caption("Video not found in dataset folder.")

    # ── TRANSLATIONS TAB ─────────────────────────────────────────────────────
    elif S.right_tab == "translations":
        st.markdown("**🔄 Supported Sentences**")
        st.caption("Show these signs in exact order to produce the sentence")

        sent_rows = [
            (1,["accident","now","help"],"There is an accident, help now!","🚨"),
            (2,["breathe","help","now"],"I can't breathe, help me now!","🚨"),
            (3,["can","help","now"],"Can someone help me now?","🚨"),
            (4,["we","drink","now"],"We want to drink now.","🏠"),
            (5,["go","store","now"],"Let's go to the store now.","🏠"),
            (6,["mother","help","now"],"Mother, please help me now.","👨‍👩‍👧"),
            (7,["family","support","now"],"I need my family's support now.","👨‍👩‍👧"),
            (8,["lonely","help","now"],"I feel lonely, please help me.","💬"),
            (9,["who","can","help"],"Who can help me?","💬"),
            (10,["what","wrong","now"],"What is wrong right now?","💬"),
        ]
        for num,signs,sentence,icon in sent_rows:
            pills = " › ".join(signs)
            st.markdown(f"""
            <div class="tr-row">
              <span class="tr-num">{icon}{num}</span>
              <div style='flex:1'>
                <div style='font-size:.78rem;font-weight:600;color:#111;margin-bottom:3px;'>{pills}</div>
                <div style='font-size:.8rem;color:#666;font-style:italic;'>"{sentence}"</div>
              </div>
            </div>""", unsafe_allow_html=True)

    # ── VOICE TAB ─────────────────────────────────────────────────────────────
    elif S.right_tab == "voice":
        st.markdown("**🎤 Voice → Text**")
        st.caption("Hearing person speaks → text shown to deaf person → spoken aloud")

        if S.stt_text:
            st.markdown(f"<div class='dc-msg voice'>"
                        f"<div class='dc-msg-text'>{S.stt_text}</div></div>",
                        unsafe_allow_html=True)

        dur2 = st.slider("Duration (sec)", 3, 15, 5, key="voice_dur2")
        if st.button("🔴 Start Recording", use_container_width=True, type="primary"):
            with st.spinner(f"Recording {dur2} seconds…"):
                txt = record_recognise(dur2)
            S.stt_text = txt
            if not txt.startswith("⚠️"):
                S.conv_msgs.append({"text":txt,"type":"voice","time":now_str()})
                S.history.append({"text":txt,"type":"voice","time":now_str()})
                speak(txt)
                st.success(f"✅ {txt}")
            else:
                st.error(txt)

        if S.stt_text and not S.stt_text.startswith("⚠️"):
            if st.button("🔊 Speak Again", use_container_width=True):
                speak(S.stt_text)
                st.toast("Speaking…",icon="🔊")

        if S.stt_history or S.conv_msgs:
            st.markdown("**Recent**")
            for item in reversed([m for m in S.conv_msgs if m["type"]=="voice"][-5:]):
                st.markdown(f"<div class='hist-item' style='padding:6px 0;font-size:.82rem;color:#555;'>"
                            f"🗣️ {item['text']} <span style='color:#aaa;font-size:.72rem;'>{item['time']}</span></div>",
                            unsafe_allow_html=True)

    # ── SETTINGS TAB ─────────────────────────────────────────────────────────
    elif S.right_tab == "settings":
        st.markdown("**⚙️ Detection Settings**")

        S.conf_thresh = st.slider("Min Confidence", 0.50, 0.95,
                                   S.conf_thresh, 0.01)
        S.stability   = st.slider("Stability Frames", 3, 12, S.stability)
        S.cooldown    = st.slider("Cooldown (sec)", 0.8, 3.0,
                                   S.cooldown, 0.1)
        S.max_w       = st.slider("Words / Sentence", 2, 5, S.max_w)
        S.warmup      = st.slider("Warmup Frames", 5, 40, S.warmup)

        st.markdown("---")
        st.markdown("**📊 Session Stats**")
        c1,c2 = st.columns(2)
        c1.metric("Words Detected", S.total_words)
        c2.metric("Sentences Made", S.total_sent)

        st.markdown("---")
        st.markdown("**ℹ️ System Info**")
        st.markdown(f"""
        <div class="st-row">
          <span class="st-label">Model Status</span>
          <span class="st-val">{'✅ Ready' if MODEL_OK else '❌ Missing'}</span>
        </div>
        <div class="st-row">
          <span class="st-label">Input Features</span>
          <span class="st-val">{MODEL_IN if MODEL_OK else 'N/A'} ({'2-hand' if MODEL_OK and MODEL_IN==126 else '1-hand' if MODEL_OK else '—'})</span>
        </div>
        <div class="st-row">
          <span class="st-label">Labels Loaded</span>
          <span class="st-val">{len(LABELS)}</span>
        </div>
        <div class="st-row">
          <span class="st-label">Version</span>
          <span class="st-val">Deaf Connect v2.0</span>
        </div>
        """, unsafe_allow_html=True)

        if not MODEL_OK:
            st.error("Model not found. Run:  python build_final.py")