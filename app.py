"""Interactive Multi-Framework Computer Vision Prototype (PyTorch + Custom Keras CNN)."""
from io import BytesIO
import time
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from model_utils import (
    PYTORCH_MODEL_NAMES,
    get_lab_transforms,
    predict_keras_binary,
    predict_pytorch,
)

st.set_page_config(page_title="AI Vision Prototype | PyTorch & Keras", layout="wide")
st.title("Multi-Framework Image Classification Prototype")
st.caption("Compare pretrained ImageNet architectures (PyTorch) against a custom-trained 64x64 CNN (Keras .h5).")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("1. Input Source")
    input_mode = st.radio("Select image source:", ["Upload Image", "Webcam Capture"])

    st.header("2. Model Selection")
    framework = st.selectbox(
        "Choose AI Framework:",
        ["Pretrained PyTorch (1,000 ImageNet Classes)", "Custom Keras CNN (.h5 Binary Model)"]
    )

    if "PyTorch" in framework:
        selected_model = st.selectbox("PyTorch Architecture:", PYTORCH_MODEL_NAMES)
        top_k = st.slider("Top-K Predictions:", min_value=1, max_value=10, value=5)
    else:
        selected_model = "Custom Keras CNN (64x64 RGB)"
        class_0 = st.text_input("Class 0 Label (Sigmoid < 0.5):", value="Class 0 (Negative)")
        class_1 = st.text_input("Class 1 Label (Sigmoid >= 0.5):", value="Class 1 (Positive)")

# --- Image Acquisition ---
raw_bytes = None
if input_mode == "Upload Image":
    uploaded = st.file_uploader("Upload JPG/PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        raw_bytes = uploaded.getvalue()
else:
    cam_img = st.camera_input("Capture image via webcam")
    if cam_img:
        raw_bytes = cam_img.getvalue()

if raw_bytes is None:
    st.info("Upload an image or capture one with your webcam from the sidebar to begin.")
    st.stop()

image = Image.open(BytesIO(raw_bytes)).convert("RGB")

# --- Main Workspace Tabs ---
tab_infer, tab_prep = st.tabs(["Model Inference & Analysis", "Preprocessing & Tensor Inspection"])

with tab_infer:
    col_img, col_res = st.columns([1, 1.3], gap="large")

    with col_img:
        st.subheader("Input Image")
        st.image(image, use_container_width=True)
        st.caption(f"Original Resolution: {image.size[0]} × {image.size[1]} px | Mode: {image.mode}")

    with col_res:
        st.subheader(f"Predictions — {selected_model}")
        start_time = time.perf_counter()
        try:
            if "PyTorch" in framework:
                predictions = predict_pytorch(image, selected_model, top_k=top_k)
            else:
                predictions = predict_keras_binary(image, (class_0, class_1), h5_path="model.h5")
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            top_pred = predictions[0]
            m1, m2 = st.columns(2)
            m1.metric("Top Prediction", top_pred["Label"])
            m2.metric("Confidence / Inference Time", f"{top_pred['Confidence']:.1%}", f"{elapsed_ms:.1f} ms")

            labels = [row["Label"] for row in predictions][::-1]
            scores = [row["Confidence"] * 100 for row in predictions][::-1]
            fig, ax = plt.subplots(figsize=(6, 2.8))
            ax.barh(labels, scores, color="#4da6ff")
            ax.set_xlabel("Confidence (%)")
            ax.set_xlim(0, 100)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig)

            for row in predictions:
                st.progress(min(max(row["Confidence"], 0.0), 1.0), text=f"{row['Label']}: {row['Confidence']:.2%}")
        except Exception as err:
            st.error(f"Inference Error: {err}")

with tab_prep:
    st.subheader("Torchvision Data Augmentation & Tensor Shapes")
    st.write("Demonstrates how image transformations alter pixel distributions and `(C, H, W)` tensor dimensions before model ingestion.")
    transform_results = get_lab_transforms(image)
    cols = st.columns(len(transform_results))
    for col, (t_name, (t_img, t_shape)) in zip(cols, transform_results.items()):
        with col:
            st.image(t_img, caption=t_name, use_container_width=True)
            st.code(f"Shape:\n{t_shape}", language="text")