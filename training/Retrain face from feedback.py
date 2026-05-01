import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import os
import csv

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
FACE_MODEL = os.path.join(BASE_DIR, "model", "face_emotion_model.h5")
FEEDBACK_CSV = os.path.join(BASE_DIR, "data", "face_feedback.csv")
FEEDBACK_DIR = os.path.join(BASE_DIR, "data", "face_feedback_images")
OUTPUT_MODEL = os.path.join(BASE_DIR, "model", "face_emotion_model.h5")

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_MAP = {e: i for i, e in enumerate(EMOTIONS)}

if not os.path.exists(FEEDBACK_CSV):
    print(" No feedback data found. Use the app first to collect samples.")
    exit()

images, labels = [], []
with open(FEEDBACK_CSV, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        img_path = row["image_path"]
        emotion = row["emotion"].lower()
        if emotion not in EMOTION_MAP:
            continue
        if not os.path.exists(img_path):
            continue

        import cv2

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (48, 48)).astype("float32") / 255.0
        images.append(img.reshape(48, 48, 1))
        labels.append(EMOTION_MAP[emotion])

if len(images) < 10:
    print(
        f"Only {len (images )} feedback samples found. Collect at least 10 before retraining."
    )
    exit()

X = np.array(images)
y = to_categorical(np.array(labels), num_classes=len(EMOTIONS))
print(f" Loaded {len (X )} feedback samples")

idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

split = max(1, int(0.8 * len(X)))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print("Loading existing model...")
model = load_model(FACE_MODEL)

for layer in model.layers[:-4]:
    layer.trainable = False
for layer in model.layers[-4:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


print("Fine-tuning...")
model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val) if len(X_val) > 0 else None,
    epochs=10,
    batch_size=16,
    callbacks=(
        [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
        if len(X_val) > 0
        else []
    ),
    verbose=1,
)


model.save(OUTPUT_MODEL)
print(f"\n Model updated and saved to {OUTPUT_MODEL }")
print(f"   Fine-tuned on {len (X_train )} samples from your own face data.")
print("\n   Restart the Streamlit app to load the updated model.")
