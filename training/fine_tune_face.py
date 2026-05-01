from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

model = load_model(
    r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant\model\face_emotion_model.h5"
)

for layer in model.layers[:-3]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


model.save(
    r"C:\Users\Sanjay Gokul\OneDrive\Desktop\mental_ai_assistant\model\face_emotion_model_v2.h5"
)
