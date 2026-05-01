"""
Flask backend for Mental AI
Run: python server.py  →  http://localhost:5000

Response priority:
  1. LLM (LLaMA 3.2 1B local) — if model downloaded and llama-cpp-python installed
  2. Rule-based fallback (response_engine.py) — always available
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2, numpy as np, base64, os, csv, pickle
from datetime import datetime
from response_engine import build_response, fuse_emotions as fuse_emo


from llm_engine import load_llm, generate_response as llm_generate

app = Flask(__name__)
CORS(app)

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
FACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_emotion_model_v2.h5")
FEEDBACK_CSV = os.path.join(BASE_DIR, "data", "face_feedback.csv")
DL_MODEL_PATH = os.path.join(BASE_DIR, "models", "text_emotion_dl.h5")
TOKENIZER_PATH = os.path.join(BASE_DIR, "models", "tokenizer.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
SKL_MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")

FACE_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CONFIDENCE_THRESHOLD = 0.40
MAX_LEN = 64


conversation_history = []

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer


class AttentionLayer(Layer):
    def build(self, input_shape):
        d = input_shape[-1]
        self.W = self.add_weight(name="W", shape=(d, d), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(d,), initializer="zeros")
        self.u = self.add_weight(name="u", shape=(d,), initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.tensordot(e, self.u, axes=1), axis=1)
        return tf.reduce_sum(x * tf.expand_dims(a, -1), axis=1)

    def get_config(self):
        return super().get_config()


print("=" * 55)
print("  Mental AI — Starting Up")
print("=" * 55)


face_model = None
try:
    face_model = tf.keras.models.load_model(FACE_MODEL_PATH)
    print("✓ Face model      (CNN, 7 emotions)")
except Exception as e:
    print(f"✗ Face model failed: {e }")


text_model_type = None
dl_model = dl_tokenizer = dl_encoder = skl_model = None

if all(os.path.exists(p) for p in [DL_MODEL_PATH, TOKENIZER_PATH, ENCODER_PATH]):
    try:
        dl_model = tf.keras.models.load_model(
            DL_MODEL_PATH, custom_objects={"AttentionLayer": AttentionLayer}
        )
        with open(TOKENIZER_PATH, "rb") as f:
            dl_tokenizer = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            dl_encoder = pickle.load(f)
        text_model_type = "dl"
        print("✓ Text model      (BiLSTM + Attention)")
    except Exception as e:
        print(f"✗ DL text model failed: {e }")

if text_model_type is None and os.path.exists(SKL_MODEL_PATH):
    try:
        import joblib

        skl_model = joblib.load(SKL_MODEL_PATH)
        text_model_type = "skl"
        print("✓ Text model      (Logistic Regression — fallback)")
    except Exception as e:
        print(f"✗ Sklearn model failed: {e }")


llm_available = load_llm()

print(f"\nText emotion model : {text_model_type or 'none'}")
print(
    f"Response engine    : {'LLM (LLaMA local)'if llm_available else 'Rule-based fallback'}"
)
print("=" * 55)


haar = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def predict_face(frame_bgr):
    if face_model is None:
        return "neutral", 0.0, []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        return "neutral", 0.0, []
    x, y, w, h = faces[0]
    roi = cv2.resize(gray[y : y + h, x : x + w], (48, 48)).astype("float32") / 255.0
    prob = face_model.predict(roi.reshape(1, 48, 48, 1), verbose=0)[0]
    idx = int(np.argmax(prob))
    return FACE_LABELS[idx], float(prob[idx]), [(int(x), int(y), int(w), int(h))]


def predict_text_emotion(text):
    if not text.strip():
        return None, 0.0
    if text_model_type == "dl":
        try:
            seq = dl_tokenizer.texts_to_sequences([text.lower()])
            pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
            prob = dl_model.predict(pad, verbose=0)[0]
            idx = int(np.argmax(prob))
            return dl_encoder.classes_[idx], float(prob[idx])
        except:
            return None, 0.0
    if text_model_type == "skl":
        try:
            prob = skl_model.predict_proba([text])[0]
            idx = np.argmax(prob)
            return skl_model.classes_[idx], float(prob[idx])
        except:
            return None, 0.0
    return None, 0.0


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/detect_face", methods=["POST"])
def detect_face():
    data = request.get_json(force=True)
    b64 = data.get("frame", "")
    if not b64:
        return jsonify(emotion="neutral", confidence=0.0, faces=[])
    try:
        arr = np.frombuffer(base64.b64decode(b64.split(",")[-1]), np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify(emotion="neutral", confidence=0.0, faces=[])
        emotion, conf, boxes = predict_face(frame)
        return jsonify(emotion=emotion, confidence=round(conf, 3), faces=boxes)
    except Exception as e:
        return jsonify(emotion="neutral", confidence=0.0, faces=[], error=str(e))


@app.route("/api/chat", methods=["POST"])
def chat():
    global conversation_history

    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    fe = data.get("face_emotion", "neutral")
    fc = float(data.get("face_conf", 0.0))

    if not text:
        return jsonify(reply="", fused="neutral")

    te, tc = predict_text_emotion(text)

    fused = fuse_emo(te, tc, fe, fc)

    reply, source = llm_generate(
        user_message=text,
        fused_emotion=fused,
        conversation_history=conversation_history,
        text_emotion=te,
        text_conf=tc,
        face_emotion=fe,
        face_conf=fc,
    )

    conversation_history.append(
        {"role": "user", "content": text, "emotion": fused or "neutral"}
    )
    conversation_history.append(
        {"role": "assistant", "content": reply, "emotion": fused or "neutral"}
    )
    if len(conversation_history) > 20:
        conversation_history = conversation_history[-20:]

    return jsonify(
        reply=reply,
        fused=fused,
        text_emotion=te,
        text_conf=round(tc or 0.0, 3),
        face_emotion=fe,
        face_conf=fc,
        model=text_model_type,
        source=source,
    )


@app.route("/api/feedback", methods=["POST"])
def feedback():
    data = request.get_json(force=True)
    emotion = data.get("emotion", "neutral")
    b64 = data.get("frame", "")
    try:
        face_dir = os.path.join(BASE_DIR, "data", "face_feedback_images", emotion)
        os.makedirs(face_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_path = os.path.join(face_dir, f"{ts }.jpg")
        if b64:
            arr = np.frombuffer(base64.b64decode(b64.split(",")[-1]), np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
                if len(faces):
                    x, y, w, h = faces[0]
                    cv2.imwrite(
                        img_path, cv2.resize(gray[y : y + h, x : x + w], (48, 48))
                    )
        os.makedirs(os.path.dirname(FEEDBACK_CSV), exist_ok=True)
        need_hdr = not os.path.exists(FEEDBACK_CSV)
        with open(FEEDBACK_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if need_hdr:
                w.writerow(["timestamp", "emotion", "image_path"])
            w.writerow([ts, emotion, img_path])
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(ok=False, error=str(e))


@app.route("/api/clear", methods=["POST"])
def clear():
    global conversation_history
    conversation_history = []
    return jsonify(ok=True)


@app.route("/api/status")
def status():
    return jsonify(
        text_model=text_model_type is not None,
        face_model=face_model is not None,
        text_model_type=text_model_type,
        llm_available=llm_available,
    )


if __name__ == "__main__":
    print("\n🧠 Mental AI → http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
