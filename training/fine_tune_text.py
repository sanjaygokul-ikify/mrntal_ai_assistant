import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

data = pd.read_csv(
    r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant\data\emotions.csv"
)

X = data["text"]
y = data["emotion"]

model = joblib.load(
    r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant\model\emotion_model.pkl"
)

model.named_steps["classifier"].set_params(class_weight="balanced")
model.fit(X, y)

joblib.dump(
    model,
    r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant\model\emotion_model_v2.pkl",
)
print("Fine-tuned text model saved")
