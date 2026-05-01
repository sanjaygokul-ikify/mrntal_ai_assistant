import streamlit as st
import streamlit.components.v1 as components
import joblib
import cv2
import numpy as np
from PIL import Image
import os
import base64
import io
import csv
from datetime import datetime
from fusion_logic import fuse_emotions, get_response

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
TEXT_MODEL = os.path.join(BASE_DIR, "model", "emotion_model.pkl")
FACE_MODEL = os.path.join(BASE_DIR, "model", "face_emotion_model.h5")
FEEDBACK_CSV = os.path.join(BASE_DIR, "data", "face_feedback.csv")

st.set_page_config(
    page_title="Mental AI",
    page_icon="icon.svg",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body {
    height: 100vh; width: 100vw;
    overflow: hidden !important;
    background: #0f0f0f;
    font-family: 'Inter', system-ui, sans-serif;
}

#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="collapsedControl"],
[data-testid="stSidebar"],
.stDeployButton,
.viewerBadge_container__r5tak { display: none !important; }

[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
section.main {
    height: 100vh !important;
    overflow: hidden !important;
    padding: 0 !important;
    background: #0f0f0f !important;
}

.main .block-container {
    padding: 0 !important;
    max-width: 100% !important;
    height: 100vh !important;
    overflow: hidden !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0 !important;
    height: 100vh !important;
    overflow: hidden !important;
}

/* Input overrides */
.stTextInput > div > div > input {
    background: #111 !important;
    border: 1px solid #222 !important;
    border-radius: 12px !important;
    color: #e0e0e0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.875rem !important;
    padding: 11px 16px !important;
    caret-color: #666 !important;
    transition: border-color 0.15s !important;
}
.stTextInput > div > div > input:focus {
    border-color: #2a2a2a !important;
    box-shadow: none !important;
}
.stTextInput > div > div > input::placeholder { color: #222 !important; }
.stTextInput label { display: none !important; }

.stFormSubmitButton > button, .stButton > button {
    background: #111 !important;
    color: #383838 !important;
    border: 1px solid #1e1e1e !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 10px 14px !important;
    width: 100% !important;
    transition: all 0.12s !important;
}
.stFormSubmitButton > button:hover, .stButton > button:hover {
    background: #161616 !important;
    color: #666 !important;
    border-color: #282828 !important;
}

[data-testid="stHorizontalBlock"] {
    gap: 0 !important;
    padding: 0 !important;
}

::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-thumb { background: #1e1e1e; border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)


for k, v in [
    ("chat_history", []),
    ("emotion_history", []),
    ("counter", 0),
    ("live_emotion", "neutral"),
    ("live_conf", 0.0),
    ("last_face_emotion", "neutral"),
    ("last_face_conf", 0.0),
    ("feedback_count", 0),
    ("pending_frame", None),
]:
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_resource
def load_text_model():
    if os.path.exists(TEXT_MODEL):
        try:
            return joblib.load(TEXT_MODEL)
        except:
            pass
    return None


@st.cache_resource
def load_face_model():
    if os.path.exists(FACE_MODEL):
        try:
            import tensorflow as tf

            return tf.keras.models.load_model(FACE_MODEL)
        except:
            pass
    return None


text_model = load_text_model()
face_model = load_face_model()
FACE_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def predict_text(text):
    if not text_model or not text.strip():
        return None, 0.0
    try:
        p = text_model.predict_proba([text])[0]
        i = np.argmax(p)
        return text_model.classes_[i], float(p[i])
    except:
        return None, 0.0


def predict_face_from_b64(b64_str):
    """Decode base64 image from JS and run face detection + emotion prediction."""
    if not face_model:
        return "neutral", 0.0, None
    try:
        img_data = base64.b64decode(b64_str.split(",")[-1])
        arr = np.array(Image.open(io.BytesIO(img_data)).convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        fc = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = fc.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        roi = (
            gray[
                faces[0][1] : faces[0][1] + faces[0][3],
                faces[0][0] : faces[0][0] + faces[0][2],
            ]
            if len(faces)
            else gray
        )
        inp = cv2.resize(roi, (48, 48)).astype("float32") / 255.0
        p = face_model.predict(inp.reshape(1, 48, 48, 1), verbose=0)[0]
        i = np.argmax(p)
        return FACE_LABELS[i], float(p[i]), arr
    except:
        return "neutral", 0.0, None


def save_feedback(emotion, arr):
    try:
        face_dir = os.path.join(BASE_DIR, "data", "face_feedback_images", emotion)
        os.makedirs(face_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_path = os.path.join(face_dir, f"{ts }.jpg")
        if arr is not None:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            fc = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            faces = fc.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            if len(faces):
                x, y, w, h = faces[0]
                cv2.imwrite(img_path, cv2.resize(gray[y : y + h, x : x + w], (48, 48)))
        os.makedirs(os.path.dirname(FEEDBACK_CSV), exist_ok=True)
        need_hdr = not os.path.exists(FEEDBACK_CSV)
        with open(FEEDBACK_CSV, "a", newline="") as f:
            wtr = csv.writer(f)
            if need_hdr:
                wtr.writerow(["timestamp", "emotion", "image_path"])
            wtr.writerow([ts, emotion, img_path])
        return True
    except:
        return False


def ecol(e):
    return {
        "happy": "#4ade80",
        "joy": "#4ade80",
        "sad": "#60a5fa",
        "fear": "#a78bfa",
        "angry": "#f87171",
        "disgust": "#fb923c",
        "neutral": "#525252",
        "surprise": "#fbbf24",
        "love": "#f472b6",
    }.get(str(e).lower(), "#525252")


def eemo(e):
    return {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "fear": "😨",
        "neutral": "😐",
        "surprise": "😲",
        "disgust": "🤢",
        "love": "❤️",
        "joy": "✨",
    }.get(str(e).lower(), "🫤")


qp = st.query_params
if "frame" in qp:
    try:
        b64 = qp["frame"]
        emotion, conf, arr = predict_face_from_b64(b64)
        st.session_state.live_emotion = emotion
        st.session_state.live_conf = conf
        st.session_state.last_face_emotion = emotion
        st.session_state.last_face_conf = conf
        if arr is not None:
            st.session_state.pending_frame = arr

        st.query_params.clear()
    except:
        pass

le = st.session_state.live_emotion
lc = st.session_state.live_conf
tm_ok = text_model is not None
fm_ok = face_model is not None


WEBCAM_HTML = f"""
<div id="cam-container" style="
    width:100%; height:100%;
    position:relative; background:#0a0a0a;
    border-radius:0; overflow:hidden;">

  <video id="video" autoplay playsinline muted
    style="width:100%;height:100%;object-fit:cover;display:block"></video>

  <canvas id="overlay" style="
    position:absolute;top:0;left:0;
    width:100%;height:100%;pointer-events:none"></canvas>

  <!-- Emotion badge -->
  <div id="badge" style="
    position:absolute; bottom:0; left:0; right:0;
    background:linear-gradient(to top,#000000dd,transparent);
    padding:22px 14px 10px;
    display:flex; align-items:flex-end; justify-content:space-between;">
    <span id="emo-name" style="
      font-family:Inter,sans-serif; font-size:0.82rem;
      font-weight:600; letter-spacing:0.06em; text-transform:uppercase;
      color:{ecol (le )};">{eemo (le )} {le }</span>
    <span id="emo-conf" style="
      font-family:Inter,sans-serif; font-size:0.64rem; color:#444;">
      {lc :.0%}</span>
  </div>

  <!-- Live pill -->
  <div style="position:absolute;top:10px;right:10px;
    background:#000000bb; border:1px solid #f9731644;
    border-radius:5px; padding:2px 8px;
    font-family:Inter,sans-serif; font-size:0.55rem;
    font-weight:600; color:#f97316; letter-spacing:0.1em;
    text-transform:uppercase; backdrop-filter:blur(4px)">
    ● LIVE
  </div>
</div>

<script>
const EMOTIONS = {{"angry":"#f87171","disgust":"#fb923c","fear":"#a78bfa",
                   "happy":"#4ade80","neutral":"#525252","sad":"#60a5fa",
                   "surprise":"#fbbf24"}};
const EMOJIS   = {{"angry":"😠","disgust":"🤢","fear":"😨","happy":"😊",
                   "neutral":"😐","sad":"😢","surprise":"😲"}};

const video   = document.getElementById('video');
const canvas  = document.getElementById('overlay');
const ctx     = canvas.getContext('2d');
const emoName = document.getElementById('emo-name');
const emoConf = document.getElementById('emo-conf');

// Start webcam
navigator.mediaDevices.getUserMedia({{video:{{width:640,height:480}},audio:false}})
  .then(stream => {{ video.srcObject = stream; }})
  .catch(e => console.error('Camera error:', e));

// Draw loop — 15fps canvas overlay
function drawLoop() {{
    if (video.readyState === 4) {{
        canvas.width  = video.videoWidth  || canvas.offsetWidth;
        canvas.height = video.videoHeight || canvas.offsetHeight;
    }}
    requestAnimationFrame(drawLoop);
}}
drawLoop();

// Send frame to Python every 1.8 seconds
let lastSent = 0;
let sending  = false;

function captureAndSend() {{
    if (sending) return;
    if (video.readyState < 2) return;
    sending = true;

    // Draw video frame to a small offscreen canvas
    const off = document.createElement('canvas');
    off.width  = 320;
    off.height = 240;
    const octx = off.getContext('2d');
    octx.drawImage(video, 0, 0, 320, 240);
    const b64 = off.toDataURL('image/jpeg', 0.7);

    // Send to Streamlit via query param
    const url = new URL(window.location.href);
    url.searchParams.set('frame', b64);
    window.location.href = url.toString();
}}

setInterval(captureAndSend, 1800);

// Update badge from parent window emotion state
function updateBadge(emotion, conf) {{
    const color = EMOTIONS[emotion] || '#525252';
    const emoji = EMOJIS[emotion]   || '😐';
    emoName.style.color = color;
    emoName.textContent = emoji + ' ' + emotion;
    emoConf.textContent = Math.round(conf * 100) + '%';
}}
</script>
"""


st.markdown(
    f"""
<div style="
  position:fixed; top:0; left:0; right:0; height:48px;
  background:#0f0f0f; border-bottom:1px solid #1c1c1c;
  display:flex; align-items:center; justify-content:space-between;
  padding:0 24px; z-index:999; font-family:Inter,sans-serif;">
  <div style="display:flex;align-items:center;gap:9px">
    <svg width="18" height="18" viewBox="0 0 100 100" fill="none">
      <circle cx="50" cy="50" r="49" fill="#161622" stroke="#252540" stroke-width="1"/>
      <path d="M22,50 Q50,28 78,50 Q50,72 22,50Z"
            fill="none" stroke="#6d28d9" stroke-width="1.5" opacity="0.8"/>
      <circle cx="50" cy="50" r="10" fill="#6d28d9" opacity="0.9"/>
      <circle cx="50" cy="50" r="4.5" fill="#0f0f0f"/>
      <circle cx="50" cy="50" r="2" fill="#a78bfa"/>
    </svg>
    <span style="font-size:0.875rem;font-weight:500;color:#d8d8d8;letter-spacing:-0.02em">
      Mental AI
    </span>
  </div>
  <div style="display:flex;align-items:center;gap:20px">
    <div style="display:flex;align-items:center;gap:5px;font-size:0.62rem;color:#333">
      <div style="width:5px;height:5px;border-radius:50%;
        background:{'#22c55e'if tm_ok else '#2a2a2a'};
        {'box-shadow:0 0 4px #22c55e88'if tm_ok else ''}"></div>text
    </div>
    <div style="display:flex;align-items:center;gap:5px;font-size:0.62rem;color:#333">
      <div style="width:5px;height:5px;border-radius:50%;
        background:{'#22c55e'if fm_ok else '#2a2a2a'};
        {'box-shadow:0 0 4px #22c55e88'if fm_ok else ''}"></div>face
    </div>
    <div style="display:flex;align-items:center;gap:5px;font-size:0.62rem;
      color:{'#f97316'if lc >0 else '#333'}">
      <div style="width:5px;height:5px;border-radius:50%;
        background:{'#f97316'if lc >0 else '#2a2a2a'};
        {'box-shadow:0 0 5px #f9731688;animation:blink 1.4s ease-in-out infinite'if lc >0 else ''}">
      </div>
      {'live · '+eemo (le )+' '+le if lc >0 else 'camera off'}
    </div>
  </div>
</div>
<style>
@keyframes blink {{0%,100%{{opacity:1}}50%{{opacity:0.3}}}}
</style>
""",
    unsafe_allow_html=True,
)


left_col, right_col = st.columns([38, 62], gap="small")


with left_col:
    st.markdown(
        """
    <div style="
      position:fixed; top:48px; left:0;
      width:38vw; bottom:0;
      background:#0c0c0c; border-right:1px solid #1c1c1c;
      display:flex; flex-direction:column;
      padding:14px 14px 14px 14px; gap:8px; overflow:hidden;">

      <div style="font-size:0.56rem;font-weight:600;letter-spacing:0.14em;
        text-transform:uppercase;color:#252525">Live Face</div>

      <div id="webcam-slot" style="
        flex:1; min-height:0; border-radius:12px;
        overflow:hidden; background:#0a0a0a;
        border:1px solid #1c1c1c; position:relative;">
    """,
        unsafe_allow_html=True,
    )

    components.html(WEBCAM_HTML, height=400, scrolling=False)

    st.markdown(
        f"""
      </div><!-- close webcam-slot -->

      <!-- Emotion row -->
      <div style="display:flex;align-items:center;justify-content:space-between;
        padding:6px 2px;flex-shrink:0">
        <span style="font-size:0.75rem;font-weight:600;letter-spacing:0.06em;
          text-transform:uppercase;color:{ecol (le )};font-family:Inter,sans-serif">
          {eemo (le )} {le }
        </span>
        <span style="font-size:0.62rem;color:#2a2a2a;font-family:Inter,sans-serif">
          {lc :.0%} confidence
        </span>
      </div>
    """,
        unsafe_allow_html=True,
    )

    fc1, fc2 = st.columns(2)
    with fc1:
        if st.button(
            f"✓ {le }",
            key=f"fby_{st .session_state .counter }",
            use_container_width=True,
        ):
            if save_feedback(le, st.session_state.pending_frame):
                st.session_state.feedback_count += 1
    with fc2:
        wrong = st.selectbox(
            "",
            [e for e in FACE_LABELS if e != le],
            key=f"fbs_{st .session_state .counter }",
            label_visibility="collapsed",
        )
    if st.button(
        f"✗ correct → {wrong }",
        key=f"fbn_{st .session_state .counter }",
        use_container_width=True,
    ):
        if save_feedback(wrong, st.session_state.pending_frame):
            st.session_state.feedback_count += 1
            st.session_state.last_face_emotion = wrong
            st.session_state.last_face_conf = 1.0

    if st.session_state.feedback_count > 0:
        st.markdown(
            f'<div style="font-size:0.56rem;color:#1e3a1e;text-align:center">'
            f"✓ {st .session_state .feedback_count } samples saved</div>",
            unsafe_allow_html=True,
        )

    if st.session_state.emotion_history:
        st.markdown(
            '<div style="font-size:0.56rem;font-weight:600;letter-spacing:0.12em;'
            'text-transform:uppercase;color:#222;margin-top:4px">History</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="display:flex;flex-wrap:wrap;gap:4px">'
            + "".join(
                f'<span style="font-size:0.56rem;color:#252525;background:#111;'
                f'border:1px solid #1a1a1a;border-radius:4px;padding:2px 5px">'
                f"{eemo (e )} {e }</span>"
                for e in st.session_state.emotion_history[-6:]
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    neg = sum(
        1
        for e in st.session_state.emotion_history[-5:]
        if e in ["sad", "angry", "fear", "disgust"]
    )
    if neg >= 3:
        st.markdown(
            '<div style="background:#110e17;border:1px solid #1d1428;border-radius:8px;'
            'padding:7px 10px;font-size:0.68rem;color:#3d2a5a;line-height:1.5;margin-top:6px">'
            "💜 You've been carrying a lot. I'm right here.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


with right_col:
    st.markdown(
        """
    <div style="
      position:fixed; top:48px; right:0;
      width:62vw; bottom:0;
      background:#0f0f0f;
      display:flex; flex-direction:column;
      overflow:hidden;">
    """,
        unsafe_allow_html=True,
    )

    if not st.session_state.chat_history:
        st.markdown(
            """
        <div style="flex:1;display:flex;flex-direction:column;align-items:center;
          justify-content:center;gap:8px;opacity:0.12;font-family:Inter,sans-serif">
          <svg width="28" height="28" viewBox="0 0 100 100" fill="none">
            <circle cx="50" cy="50" r="49" fill="#161622" stroke="#6d28d9" stroke-width="1"/>
            <path d="M22,50 Q50,28 78,50 Q50,72 22,50Z"
                  fill="none" stroke="#6d28d9" stroke-width="2" opacity="0.5"/>
            <circle cx="50" cy="50" r="10" fill="#6d28d9" opacity="0.5"/>
          </svg>
          <div style="font-size:0.95rem;font-weight:500;color:#e0e0e0">
            How are you feeling today?
          </div>
          <div style="font-size:0.72rem;color:#888">I'm here — just start typing.</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        msgs = """
        <div id="chatbox" style="
          flex:1; overflow-y:auto; overflow-x:hidden;
          padding:20px 0 8px; font-family:Inter,sans-serif;">
        """
        for entry in st.session_state.chat_history[-30:]:
            tags = ""
            if entry.get("te"):
                c = ecol(entry["te"])
                tags += f'<span style="font-size:0.58rem;font-weight:500;padding:2px 7px;border-radius:999px;opacity:0.65;background:{c }18;border:1px solid {c }28;color:{c }">text · {entry ["te"]} {entry ["tc"]:.0%}</span>'
            if entry.get("fe"):
                c = ecol(entry["fe"])
                tags += f'<span style="font-size:0.58rem;font-weight:500;padding:2px 7px;border-radius:999px;opacity:0.65;background:{c }18;border:1px solid {c }28;color:{c }">face · {entry ["fe"]} {entry ["fc"]:.0%}</span>'
            if entry.get("fused"):
                c = ecol(entry["fused"])
                tags += f'<span style="font-size:0.58rem;font-weight:500;padding:2px 7px;border-radius:999px;opacity:0.75;background:{c }20;border:1px solid {c }40;color:{c }">◎ {entry ["fused"]}</span>'

            msgs += f"""
            <div style="max-width:640px;margin:0 auto;padding:0 18px 2px">
              {'<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:4px">'+tags +'</div>'if tags else ''}
              <div style="display:flex;justify-content:flex-end;margin-bottom:2px">
                <div style="background:#171717;border:1px solid #242424;
                  border-radius:14px 14px 4px 14px;padding:9px 13px;
                  font-size:0.855rem;line-height:1.6;color:#ccc;
                  max-width:76%;word-wrap:break-word">{entry ["user"]}</div>
              </div>
              <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:14px">
                <div style="width:24px;height:24px;border-radius:50%;background:#161626;
                  border:1px solid #252540;display:flex;align-items:center;
                  justify-content:center;flex-shrink:0;margin-top:2px">
                  <svg width="11" height="11" viewBox="0 0 100 100" fill="none">
                    <path d="M22,50 Q50,28 78,50 Q50,72 22,50Z"
                          fill="none" stroke="#6d28d9" stroke-width="3.5"/>
                    <circle cx="50" cy="50" r="9" fill="#6d28d9"/>
                  </svg>
                </div>
                <div style="font-size:0.855rem;line-height:1.7;color:#d0d0d0;
                  max-width:80%;word-wrap:break-word;padding-top:3px">
                  {entry ["ai"]}
                </div>
              </div>
            </div>"""

        msgs += '<div id="chat-bottom" style="height:1px"></div></div>'
        msgs += """
        <script>
        (function(){
          function s(){
            var c=document.getElementById('chatbox');
            if(c) c.scrollTop=c.scrollHeight;
          }
          s(); setTimeout(s,200); setTimeout(s,600);
        })();
        </script>"""
        st.markdown(msgs, unsafe_allow_html=True)

    st.markdown(
        """
    <div style="border-top:1px solid #1c1c1c;background:#0f0f0f;
      padding:10px 18px 14px;flex-shrink:0">
    """,
        unsafe_allow_html=True,
    )

    if st.session_state.emotion_history:
        tags = "".join(
            f'<span style="font-size:0.56rem;color:#252525;background:#111;'
            f'border:1px solid #1a1a1a;border-radius:4px;padding:1px 5px">'
            f"{eemo (e )} {e }</span>"
            for e in st.session_state.emotion_history[-6:]
        )
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:5px;margin-bottom:7px;'
            f'flex-wrap:wrap;font-family:Inter,sans-serif">'
            f'<span style="font-size:0.54rem;font-weight:600;letter-spacing:0.12em;'
            f'text-transform:uppercase;color:#1e1e1e">Recent</span>{tags }</div>',
            unsafe_allow_html=True,
        )

    with st.form(key=f"f_{st .session_state .counter }", clear_on_submit=True):
        ci1, ci2, ci3 = st.columns([8, 1, 1])
        with ci1:
            user_text = st.text_input(
                "msg", placeholder="Message Mental AI  ↵", label_visibility="collapsed"
            )
        with ci2:
            send = st.form_submit_button("↑", use_container_width=True)
        with ci3:
            clear = st.form_submit_button("⊘", use_container_width=True)

    st.markdown("</div></div>", unsafe_allow_html=True)


if clear:
    st.session_state.chat_history = []
    st.session_state.emotion_history = []
    st.rerun()

if send and user_text.strip():
    te, tc = predict_text(user_text)
    fe = st.session_state.last_face_emotion
    fc = st.session_state.last_face_conf
    fused = fuse_emotions(te, tc, fe, fc)
    reply = get_response(fused, user_text, st.session_state.emotion_history)

    st.session_state.chat_history.append(
        {
            "user": user_text,
            "ai": reply,
            "te": te,
            "tc": tc,
            "fe": fe,
            "fc": fc,
            "fused": fused,
        }
    )
    if fused:
        st.session_state.emotion_history.append(fused)
    st.session_state.counter += 1
    st.rerun()
