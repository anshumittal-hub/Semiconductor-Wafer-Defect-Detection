import os
import numpy as np
import streamlit as st
import tensorflow as tf
import cv2

from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="Semiconductor Wafer Defect Detection",
    page_icon="🔬",
    layout="wide"
)

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_PATH, "models")


# Search in Models folder and repository root
def find_file(filename):
    locations = [
        os.path.join(MODEL_DIR, filename),
        os.path.join(BASE_PATH, filename)
    ]

    for path in locations:
        if os.path.isfile(path):
            return path

    return None


MODEL_PATH = find_file("semiconductor_wafer_final.keras")
CLASS_PATH = find_file("class_names.npy")


st.title("Semiconductor Wafer Defect Detection System")
st.write("CNN-based semiconductor wafer defect classification.")


# Check files before loading
if MODEL_PATH is None:
    st.error(
        "Model file not found. Please check that "
        "semiconductor_wafer_final.keras is uploaded "
        "inside models or the repository root."
    )
    st.stop()

if CLASS_PATH is None:
    st.error(
        "class_names.npy not found. Please upload it "
        "inside models or the repository root."
    )
    st.stop()


@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(
        path,
        compile=False
    )


try:
    model = load_model(MODEL_PATH)
    class_names = np.load(
        CLASS_PATH,
        allow_pickle=True
    ).tolist()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


uploaded_file = st.file_uploader(
    "Upload Wafer Map",
    type=["npy", "png", "jpg", "jpeg"]
)


def preprocess(file):

    if file.name.lower().endswith(".npy"):
        wafer = np.load(BytesIO(file.getvalue()))
        wafer = np.squeeze(wafer)

    else:
        image = Image.open(file).convert("L")
        image = np.array(image)

        wafer = np.rint(
            image.astype(np.float32) / 127.5
        )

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

    return model_input, wafer


if uploaded_file is not None:

    try:
        model_input, wafer = preprocess(uploaded_file)

        prediction = model.predict(
            model_input,
            verbose=0
        )[0]

        if len(prediction) != len(class_names):
            raise ValueError(
                "Model and class names mismatch."
            )

        index = int(np.argmax(prediction))

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                Image.fromarray(
                    (wafer * 127).astype(np.uint8)
                ),
                caption="Wafer Map Preview"
            )

        with col2:
            st.success(
                f"Predicted Defect: {class_names[index]}"
            )

            st.metric(
                "Confidence",
                f"{prediction[index] * 100:.2f}%"
            )

        st.subheader("Class Probabilities")

        for name, score in zip(class_names, prediction):
            st.write(f"{name}: {score * 100:.2f}%")
            st.progress(float(score))

    except Exception as e:
        st.error(f"Prediction failed: {e}")
