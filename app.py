# ==========================================
# SEMICONDUCTOR WAFER DEFECT DETECTION
# SIMPLE GRADIO DASHBOARD
# ==========================================

import os
import numpy as np
import gradio as gr
import tensorflow as tf
import cv2

from PIL import Image

# 1. PROJECT PATHS
BASE_PATH = "/content/drive/MyDrive/Semiconductor_AI_Project"
MODEL_DIR = os.path.join(BASE_PATH, "Models")

# 2. FIND SAVED MODEL
model_files = [
    "semiconductor_wafer_final.keras",
    "final_wafer_cnn.keras",
    "best_wafer_model.keras",
    "best_wafer_cnn.keras"
]

MODEL_PATH = None

for filename in model_files:
    path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(path):
        MODEL_PATH = path
        break

if MODEL_PATH is None:
    raise FileNotFoundError("No saved model found in Models folder.")

# 3. LOAD MODEL
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded:", MODEL_PATH)
print("Model input shape:", model.input_shape)

# 4. LOAD CLASS NAMES
CLASS_PATH = os.path.join(MODEL_DIR, "class_names.npy")

if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError("class_names.npy not found.")

class_names = np.load(CLASS_PATH, allow_pickle=True)
class_names = [str(x) for x in class_names.tolist()]

print("Classes:", class_names)

# 5. PREPROCESS INPUT
def preprocess_wafer(file_path):

    if file_path is None:
        raise ValueError("Please upload a wafer map.")

    if file_path.lower().endswith(".npy"):

        wafer = np.load(file_path)
        wafer = np.squeeze(wafer)

    else:

        image = Image.open(file_path).convert("L")
        image = np.array(image)

        # Convert grayscale image into 3 wafer-map levels
        wafer = np.rint(image.astype(np.float32) / 127.5)

    if wafer.ndim != 2:
        raise ValueError("Input must be a 2D wafer map.")

    wafer = np.nan_to_num(wafer)
    wafer = np.clip(wafer, 0, 2)

    wafer = cv2.resize(
        wafer.astype(np.uint8),
        (64, 64),
        interpolation=cv2.INTER_NEAREST
    )

    model_input = wafer.astype(np.float32)
    model_input = model_input.reshape(1, 64, 64, 1)

    preview = Image.fromarray(
        (wafer * 127).astype(np.uint8)
    ).convert("RGB")

    return model_input, preview

# 6. PREDICTION FUNCTION
def predict_defect(file_path):

    try:

        model_input, preview = preprocess_wafer(file_path)

        predictions = model.predict(
            model_input,
            verbose=0
        )[0]

        if len(predictions) != len(class_names):
            raise ValueError("Model output and class names do not match.")

        index = int(np.argmax(predictions))
        predicted_class = class_names[index]
        confidence = float(predictions[index]) * 100

        result = (
            f"Predicted Defect: {predicted_class}\n"
            f"Confidence: {confidence:.2f}%"
        )

        probabilities = {
            class_names[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(class_names))
        }

        return result, preview, probabilities

    except Exception as e:
        raise gr.Error(f"Prediction failed: {str(e)}")

# 7. CREATE DASHBOARD
demo = gr.Interface(
    fn=predict_defect,
    inputs=gr.File(
        label="Upload Wafer Map",
        file_types=[".npy", ".png", ".jpg", ".jpeg"],
        type="filepath"
    ),
    outputs=[
        gr.Textbox(label="Prediction Result"),
        gr.Image(label="Wafer Map Preview"),
        gr.Label(label="Class Probabilities")
    ],
    title="Semiconductor Wafer Defect Detection System",
    description=(
        "AI-powered wafer defect classification using CNN. "
        "Upload a wafer map to predict its defect category. "
        "For reliable predictions, prefer original .npy wafer maps."
    )
)

print("Starting dashboard...")

demo.launch(
    share=True,
    debug=True
)