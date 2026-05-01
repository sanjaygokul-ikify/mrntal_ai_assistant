"""
Deep Learning Text Emotion Classifier
Architecture: Embedding → CNN → BiLSTM → Attention → Dense
Framework: TensorFlow / Keras

Run: python train_text_model_dl.py
"""

import os, pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    GlobalMaxPooling1D,
    Conv1D,
    Layer,
    Concatenate,
    BatchNormalization,
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
DATA_FILE = os.path.join(BASE_DIR, "data", "emotions.csv")
MODEL_FILE = os.path.join(BASE_DIR, "model", "text_emotion_dl.h5")
TOKENIZER_FILE = os.path.join(BASE_DIR, "model", "tokenizer.pkl")
ENCODER_FILE = os.path.join(BASE_DIR, "model", "label_encoder.pkl")

MAX_WORDS, MAX_LEN, EMBED_DIM = 30000, 64, 128
LSTM_UNITS, BATCH_SIZE, EPOCHS, DROPOUT = 128, 128, 50, 0.35


print("Loading data...")
df = pd.read_csv(DATA_FILE)
df = df.dropna(subset=["text", "emotion"])
df["text"] = df["text"].astype(str).str.strip().str.lower()
df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
df = df[df["text"].str.split().str.len() >= 2].drop_duplicates(subset="text")
counts = df["emotion"].value_counts()
df = df[df["emotion"].isin(counts[counts >= 100].index)]
df = (
    df.groupby("emotion", group_keys=False)
    .apply(lambda g: g.sample(min(len(g), 8000), random_state=42))
    .reset_index(drop=True)
)
print(f"Rows: {len (df )}\n{df ['emotion'].value_counts ()}")


le = LabelEncoder()
y_int = le.fit_transform(df["emotion"])
NUM_CLASSES = len(le.classes_)
y_cat = tf.keras.utils.to_categorical(y_int, NUM_CLASSES)
print(f"\nClasses: {list (le .classes_ )}")


tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(df["text"])
X = pad_sequences(
    tokenizer.texts_to_sequences(df["text"]),
    maxlen=MAX_LEN,
    padding="post",
    truncating="post",
)


X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y_cat, test_size=0.10, random_state=42, stratify=y_int
)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.11, random_state=42, stratify=np.argmax(y_tmp, axis=1)
)
print(f"\nTrain:{len (X_train )} Val:{len (X_val )} Test:{len (X_test )}")


class AttentionLayer(Layer):
    """
    Learns WHICH words matter most for emotion.

    "I was happy but now I feel really sad"
     →  sad(0.44) really(0.12) happy(0.15) but(0.08) feel(0.09)
     →  model focuses on "sad" and "really sad"
    """

    def build(self, input_shape):
        d = input_shape[-1]
        self.W = self.add_weight("W", (d, d), initializer="glorot_uniform")
        self.b = self.add_weight("b", (d,), initializer="zeros")
        self.u = self.add_weight("u", (d,), initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.tensordot(e, self.u, axes=1), axis=1)
        return tf.reduce_sum(x * tf.expand_dims(a, -1), axis=1)

    def get_config(self):
        return super().get_config()


inp = Input(shape=(MAX_LEN,))
x = Embedding(MAX_WORDS, EMBED_DIM, input_length=MAX_LEN)(inp)
x = Dropout(DROPOUT)(x)


x = Conv1D(128, 3, activation="relu", padding="same")(x)
x = BatchNormalization()(x)
x = Conv1D(128, 3, activation="relu", padding="same")(x)
x = BatchNormalization()(x)
x = Dropout(0.2)(x)


x = Bidirectional(
    LSTM(LSTM_UNITS, return_sequences=True, dropout=0.2, recurrent_dropout=0.1)
)(x)


att = AttentionLayer()(x)
pool = GlobalMaxPooling1D()(x)
x = Concatenate()([att, pool])
x = BatchNormalization()(x)
x = Dropout(DROPOUT)(x)

x = Dense(256, activation="relu")(x)
x = BatchNormalization()(x)
x = Dropout(DROPOUT)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.2)(x)
out = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inp, out)
model.compile(Adam(0.001), "categorical_crossentropy", ["accuracy"])
model.summary()


cw = compute_class_weight("balanced", classes=np.unique(y_int), y=y_int)
class_weights = dict(enumerate(cw))


print("\nTraining...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
        ModelCheckpoint(
            MODEL_FILE, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ],
    verbose=1,
)


y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
y_true = np.argmax(y_test, axis=1)
acc = accuracy_score(y_true, y_pred)
print(f"\nTest Accuracy: {acc *100 :.1f}%")
print(classification_report(y_true, y_pred, target_names=le.classes_))


def predict(text):
    p = model.predict(
        pad_sequences(
            tokenizer.texts_to_sequences([text.lower()]), maxlen=MAX_LEN, padding="post"
        ),
        verbose=0,
    )[0]
    i = np.argsort(p)[::-1][:3]
    return [(le.classes_[j], f"{p [j ]:.0%}") for j in i]


print("\n── Sanity Check ──")
for t, exp in [
    ("hey", "neutral"),
    ("how r u", "neutral"),
    ("i feel really sad today", "sad"),
    ("i am so angry", "angry"),
    ("i love this so much", "happy"),
    ("i'm scared of failing", "fear"),
    ("i feel so alone", "sad"),
    ("i was happy but now i'm really not", "sad"),
    ("not bad at all", "happy"),
    ("my girlfriend and i broke up", "sad"),
]:
    top = predict(t)
    print(f"  {t !r :45s} → {top [0 ][0 ]:10s} {top [0 ][1 ]}  (expected: {exp })")


with open(TOKENIZER_FILE, "wb") as f:
    pickle.dump(tokenizer, f)
with open(ENCODER_FILE, "wb") as f:
    pickle.dump(le, f)

print(f"\n✅ Model     → {MODEL_FILE }")
print(f"✅ Tokenizer → {TOKENIZER_FILE }")
print(f"✅ Encoder   → {ENCODER_FILE }")
print("\nNow update server.py — see the updated version below.")
