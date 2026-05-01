import os
import pandas as pd

BASE_DIR = r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_FILE = os.path.join(DATA_DIR, "emotions.csv")
ORIG_FILE = os.path.join(DATA_DIR, "emotions_original_backup.csv")

os.makedirs(DATA_DIR, exist_ok=True)

all_dfs = []


if os.path.exists(OUT_FILE) and not os.path.exists(ORIG_FILE):
    import shutil

    shutil.copy(OUT_FILE, ORIG_FILE)
    print(f"✓ Original data backed up to emotions_original_backup.csv")


if os.path.exists(ORIG_FILE):
    df_orig = pd.read_csv(ORIG_FILE)
    if "text" in df_orig.columns and "emotion" in df_orig.columns:
        all_dfs.append(df_orig[["text", "emotion"]])
        print(f"✓ Your original data: {len (df_orig )} rows")


print("\nDownloading dataset 1: dair-ai/emotion from HuggingFace...")
try:
    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion", split="train+validation+test")
    label_map = {
        0: "sadness",
        1: "joy",
        2: "love",
        3: "anger",
        4: "fear",
        5: "surprise",
    }
    rows = [{"text": row["text"], "emotion": label_map[row["label"]]} for row in ds]
    df1 = pd.DataFrame(rows)

    df1["emotion"] = df1["emotion"].replace(
        {"sadness": "sad", "joy": "happy", "anger": "angry"}
    )
    all_dfs.append(df1[["text", "emotion"]])
    print(f"✓ Dataset 1 loaded: {len (df1 )} rows")
    print(f"  Labels: {df1 ['emotion'].value_counts ().to_dict ()}")
except Exception as e:
    print(f"✗ Dataset 1 failed: {e }")
    print("  Run: pip install datasets")


print("\nDownloading dataset 2: emotions (large) from HuggingFace...")
try:
    from datasets import load_dataset

    ds2 = load_dataset("jeffnyman/emotions", split="train")
    rows2 = [{"text": row["text"], "emotion": row["label"]} for row in ds2]
    df2 = pd.DataFrame(rows2)
    df2["emotion"] = df2["emotion"].replace(
        {"sadness": "sad", "joy": "happy", "anger": "angry"}
    )

    df2 = (
        df2.groupby("emotion")
        .apply(lambda g: g.sample(min(len(g), 10000), random_state=42))
        .reset_index(drop=True)
    )
    all_dfs.append(df2[["text", "emotion"]])
    print(f"✓ Dataset 2 loaded: {len (df2 )} rows (sampled)")
    print(f"  Labels: {df2 ['emotion'].value_counts ().to_dict ()}")
except Exception as e:
    print(f"✗ Dataset 2 failed: {e }")


print("\nDownloading dataset 3: google go_emotions from HuggingFace...")
try:
    from datasets import load_dataset

    ds3 = load_dataset(
        "google-research-datasets/go_emotions", "simplified", split="train"
    )

    label_names = ds3.features["labels"].feature.names
    GO_MAP = {
        "anger": "angry",
        "annoyance": "angry",
        "disapproval": "angry",
        "sadness": "sad",
        "grief": "sad",
        "remorse": "sad",
        "disappointment": "sad",
        "fear": "fear",
        "nervousness": "fear",
        "joy": "happy",
        "amusement": "happy",
        "excitement": "happy",
        "gratitude": "happy",
        "admiration": "happy",
        "approval": "happy",
        "love": "happy",
        "surprise": "surprise",
        "realization": "surprise",
        "disgust": "disgust",
        "neutral": "neutral",
        "curiosity": "neutral",
        "confusion": "neutral",
    }
    rows3 = []
    for row in ds3:
        if not row["labels"]:
            continue
        raw = label_names[row["labels"][0]]
        mapped = GO_MAP.get(raw)
        if mapped:
            rows3.append({"text": row["text"], "emotion": mapped})
    df3 = pd.DataFrame(rows3)

    df3 = (
        df3.groupby("emotion")
        .apply(lambda g: g.sample(min(len(g), 8000), random_state=42))
        .reset_index(drop=True)
    )
    all_dfs.append(df3[["text", "emotion"]])
    print(f"✓ Dataset 3 loaded: {len (df3 )} rows")
    print(f"  Labels: {df3 ['emotion'].value_counts ().to_dict ()}")
except Exception as e:
    print(f"✗ Dataset 3 failed: {e }")


if not all_dfs:
    print(
        "\n No datasets loaded. Check your internet connection and run: pip install datasets"
    )
    exit()

print("\nMerging all datasets...")
merged = pd.concat(all_dfs, ignore_index=True)


merged["text"] = merged["text"].astype(str).str.strip()
merged["emotion"] = merged["emotion"].astype(str).str.strip().str.lower()
merged = merged.dropna()
merged = merged[merged["text"].str.len() > 3]
merged = merged[merged["text"].str.split().str.len() >= 2]
merged = merged.drop_duplicates(subset="text")

print(f"\n── Final Dataset ──")
print(f"Total rows:  {len (merged )}")
print(f"Emotions:\n{merged ['emotion'].value_counts ()}")

merged.to_csv(OUT_FILE, index=False)
print(f"\n✅ Saved to {OUT_FILE }")
print("\nNow run: python train_text_model.py")
