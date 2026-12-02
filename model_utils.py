"""Backend utilities for image preprocessing and multi-framework inference (PyTorch & Keras)."""
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image

PYTORCH_MODEL_NAMES = [
    "ResNet-18 (Fast, Lightweight)",
    "ResNet-50 (Higher Accuracy)",
    "MobileNet V3 Large (Mobile-Optimized)",
    "EfficientNet-B0 (Balanced Efficiency)",
]

def get_lab_transforms(image: Image.Image) -> dict[str, tuple[Image.Image, tuple[int, ...]]]:
    """Applies torchvision transforms and returns PIL previews + tensor shapes."""
    from torchvision import transforms

    to_tensor = transforms.ToTensor()
    transform_ops = {
        "Original (RGB)": transforms.Compose([]),
        "Grayscale (1-Channel)": transforms.Grayscale(num_output_channels=1),
        "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
        "Random Crop (150x150)": transforms.RandomCrop(150),
        "Color Jitter": transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    }
    results = {}
    for name, tfm in transform_ops.items():
        transformed_img = tfm(image)
        tensor_shape = tuple(to_tensor(transformed_img).shape)
        results[name] = (transformed_img, tensor_shape)
    return results

@st.cache_resource(show_spinner=False)
def load_pytorch_model(model_key: str):
    """Loads and caches a pretrained PyTorch model in evaluation mode."""
    from torchvision import models

    registry = {
        "ResNet-18 (Fast, Lightweight)": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "ResNet-50 (Higher Accuracy)": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "MobileNet V3 Large (Mobile-Optimized)": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
        "EfficientNet-B0 (Balanced Efficiency)": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    }
    builder, weights = registry[model_key]
    model = builder(weights=weights)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"]

@st.cache_resource(show_spinner=False)
def load_custom_keras_model(h5_path: str = "model.h5"):
    """Loads and caches the custom binary CNN (.h5) model."""
    import tensorflow as tf

    resolved_path = Path(__file__).resolve().parent / h5_path
    if not resolved_path.exists():
        return None
    return tf.keras.models.load_model(str(resolved_path))

def predict_pytorch(image: Image.Image, model_key: str, top_k: int = 5) -> list[dict]:
    """Runs PyTorch inference and returns top-k predicted labels with probabilities."""
    import torch

    model, preprocess, categories = load_pytorch_model(model_key)
    input_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(input_tensor)[0], dim=0)
    top_probs, top_idxs = torch.topk(probs, k=top_k)
    return [
        {"Label": categories[idx.item()], "Confidence": float(prob.item())}
        for prob, idx in zip(top_probs, top_idxs)
    ]

def predict_keras_binary(image: Image.Image, class_names: tuple[str, str], h5_path: str = "model.h5") -> list[dict]:
    """Preprocesses image to 64x64x3 and runs inference on the custom Keras .h5 CNN."""
    model = load_custom_keras_model(h5_path)
    if model is None:
        raise FileNotFoundError(f"Could not find '{h5_path}' in the repository root.")
    resized = image.resize((64, 64))
    img_array = np.expand_dims(np.array(resized, dtype=np.float32) / 255.0, axis=0)
    prob_pos = float(model.predict(img_array, verbose=0)[0][0])
    results = [
        {"Label": class_names[1], "Confidence": prob_pos},
        {"Label": class_names[0], "Confidence": 1.0 - prob_pos},
    ]
    return sorted(results, key=lambda x: x["Confidence"], reverse=True)
