import os
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WaferIQ | Semiconductor Inspection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# PROFESSIONAL UI STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

.metric-card {
    background: #172338;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #263750;
    margin-bottom: 15px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #38bdf8;
    font-size: 27px;
    font-weight: 700;
}

.result-card {
    background: linear-gradient(
        135deg,
        #102b3f,
        #172554
    );
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #2563eb;
}

.section-title {
    color: #38bdf8;
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #172338;
    padding: 18px;
    border-radius: 12px;
    border: 1px dashed #38bdf8;
}

.stButton button,
.stDownloadButton button {
    background-color: #0284c7;
    color: white;
    border-radius: 8px;
    border: none;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_PATH, "models")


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


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🔬 WaferIQ")

    st.caption("AI-Powered Semiconductor Inspection")

    st.markdown("---")

    st.markdown("### Project Information")

    st.write("**Model:** Convolutional Neural Network")

    st.write("**Framework:** TensorFlow / Keras")

    st.write("**Dataset:** WM-811K")

    st.write("**Task:** 9-Class Classification")

    st.markdown("---")

    st.markdown("### Supported Defect Classes")

    defect_classes = [
        "Center",
        "Donut",
        "Edge-Loc",
        "Edge-Ring",
        "Loc",
        "Near-full",
        "Random",
        "Scratch",
        "None"
    ]

    for defect in defect_classes:
        st.write("•", defect)

    st.markdown("---")

    st.caption("Developed by Anshu Mittal")

    st.caption("Computer Vision | Deep Learning")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("# Semiconductor Wafer Inspection")

st.markdown(
    "AI-powered wafer map defect classification and "
    "automated visual inspection dashboard."
)

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AI MODEL</div>
        <div class="metric-value">CNN</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">CLASSIFICATION</div>
        <div class="metric-value">9 Classes</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">DATASET</div>
        <div class="metric-value">WM-811K</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

if MODEL_PATH is None:

    st.error(
        "Model file not found. Check the models folder."
    )

    st.stop()


if CLASS_PATH is None:

    st.error(
        "Class names file not found. Check the models folder."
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


st.success("AI model loaded successfully.")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess(file):

    if file.name.lower().endswith(".npy"):

        wafer = np.load(
            BytesIO(file.getvalue())
        )

        wafer = np.squeeze(wafer)

    else:

        image = Image.open(file).convert("L")

        image = np.array(image)

        wafer = np.rint(
            image.astype(np.float32) / 127.5
        )

    if wafer.ndim != 2:

        raise ValueError(
            "Input must be a 2D wafer map."
        )

    wafer = np.nan_to_num(wafer)

    wafer = np.clip(wafer, 0, 2)

    wafer = cv2.resize(
        wafer.astype(np.uint8),
        (64, 64),
        interpolation=cv2.INTER_NEAREST
    )

    model_input = wafer.astype(np.float32)

    model_input = model_input.reshape(
        1, 64, 64, 1
    )

    return model_input, wafer


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

st.markdown("## Upload Wafer Map")

st.write(
    "Upload a wafer map to analyze its defect pattern."
)

uploaded_file = st.file_uploader(
    "Choose a wafer map",
    type=["npy", "png", "jpg", "jpeg"],
    help="Supported formats: NPY, PNG, JPG and JPEG"
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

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

        if not np.all(np.isfinite(prediction)):

            raise ValueError(
                "Model returned invalid prediction scores."
            )

        index = int(np.argmax(prediction))

        predicted_class = class_names[index]

        confidence = float(prediction[index])

        # ------------------------------------------
        # RESULTS HEADER
        # ------------------------------------------

        st.markdown("---")

        st.markdown("## Inspection Results")

        left, right = st.columns([1.2, 1])

        # ------------------------------------------
        # WAFER PREVIEW
        # ------------------------------------------

        with left:

            st.markdown(
                '<div class="section-title">Wafer Map Preview</div>',
                unsafe_allow_html=True
            )

            wafer_image = Image.fromarray(
                (wafer * 127).astype(np.uint8)
            )

            st.image(
                wafer_image,
                use_container_width=True
            )

            st.caption(
                f"Uploaded file: {uploaded_file.name}"
            )

        # ------------------------------------------
        # PREDICTION RESULT
        # ------------------------------------------

        with right:

            st.markdown(
                '<div class="section-title">AI Classification</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-card">

                    <p>Predicted Defect Category</p>

                    <h1>{predicted_class}</h1>

                    <p>Model Confidence</p>

                    <h2>{confidence * 100:.2f}%</h2>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                float(np.clip(confidence, 0, 1))
            )

            st.caption(
                "Confidence is the model's output score, "
                "not necessarily a calibrated probability."
            )

        # ------------------------------------------
        # CLASS PROBABILITIES
        # ------------------------------------------

        st.markdown("---")

        st.markdown("## Class-wise Prediction Scores")

        sorted_results = sorted(
            zip(class_names, prediction),
            key=lambda x: x[1],
            reverse=True
        )

        for name, score in sorted_results:

            col_a, col_b = st.columns([1, 4])

            with col_a:

                st.write(f"**{name}**")

            with col_b:

                st.progress(
                    float(np.clip(score, 0, 1))
                )

                st.caption(
                    f"{score * 100:.2f}%"
                )

        # ------------------------------------------
        # DOWNLOAD REPORT
        # ------------------------------------------

        st.markdown("---")

        st.markdown("## Download Inspection Report")

        report = f"""
SEMICONDUCTOR WAFER INSPECTION REPORT

Project: WaferIQ
Model: CNN
Dataset: WM-811K

Uploaded File: {uploaded_file.name}

Predicted Defect: {predicted_class}

Model Confidence: {confidence * 100:.2f}%

CLASS-WISE MODEL SCORES
"""

        for name, score in sorted_results:

            report += (
                f"\n{name}: {score * 100:.2f}%"
            )

        st.download_button(
            label="Download Prediction Report",
            data=report,
            file_name="wafer_inspection_report.txt",
            mime="text/plain"
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

else:

    st.info(
        "Upload a wafer map to begin AI-powered inspection."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        WaferIQ | Semiconductor Wafer Defect Detection<br>
        Deep Learning • Computer Vision • AI Research
    </div>
    """,
    unsafe_allow_html=True
)
