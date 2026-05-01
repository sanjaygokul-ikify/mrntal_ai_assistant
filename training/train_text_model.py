import pandas as pd
import joblib
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
DATA_FILE = os.path.join(BASE_DIR, "data", "emotions.csv")
MODEL_FILE = os.path.join(BASE_DIR, "model", "emotion_model.pkl")


print("Loading dataset...")
df = pd.read_csv(DATA_FILE)
print(f"Raw rows: {len (df )}")
print(f"Emotions:\n{df ['emotion'].value_counts ()}\n")


df = df.dropna(subset=["text", "emotion"])
df["text"] = df["text"].astype(str).str.strip()
df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
df = df[df["text"].str.split().str.len() >= 2]
df = df.drop_duplicates(subset="text")


counts = df["emotion"].value_counts()
valid = counts[counts >= 100].index.tolist()
df = df[df["emotion"].isin(valid)]
print(f"Kept emotions: {valid }")


df = (
    df.groupby("emotion", group_keys=False)
    .apply(lambda g: g.sample(min(len(g), 8000), random_state=42))
    .reset_index(drop=True)
)

print(f"\nBalanced dataset: {len (df )} rows")
print(df["emotion"].value_counts())

X = df["text"]
y = df["emotion"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=60000,
                sublinear_tf=True,
                min_df=2,
                strip_accents="unicode",
                analyzer="word",
                stop_words="english",
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                C=5.0,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining...")
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc :.4f}  ({acc *100 :.1f}%)\n")
print(classification_report(y_test, y_pred))


test_phrases = [
    ("hey", "→ should be neutral"),
    ("how are you", "→ should be neutral"),
    ("i am so angry right now", "→ should be angry"),
    ("i feel really sad today", "→ should be sad"),
    ("this is amazing i love it", "→ should be happy"),
    ("i'm scared of failing", "→ should be fear"),
    ("i feel so lonely", "→ should be sad"),
    ("today was a great day", "→ should be happy"),
    ("i hate everything", "→ should be angry"),
    ("i'm nervous about tomorrow", "→ should be fear"),
]

print("\n── Sanity Check ──")
for phrase, expected in test_phrases:
    proba = model.predict_proba([phrase])[0]
    classes = model.classes_
    top_idx = proba.argsort()[-3:][::-1]
    top = [(classes[i], f"{proba [i ]:.0%}") for i in top_idx]
    print(f"  {phrase !r :40s} {expected }")
    print(f"  {'':40s} got: {top [0 ][0 ]} {top [0 ][1 ]}  (top3: {top })")
    print()


joblib.dump(model, MODEL_FILE)
print(f"✅ Model saved → {MODEL_FILE }")
