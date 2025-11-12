import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np

# ---------------- Config ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 2
IMG_SIZE = 128
CLASS_NAMES = ["Normal", "Glaucoma"]

# Project paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "glaucoma_mobilenet_best.pth")

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    # Initialize MobileNetV2
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
    model = model.to(DEVICE)

    # Load checkpoint safely
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    filtered_state_dict = {}
    model_state = model.state_dict()
    for k, v in checkpoint.items():
        if k in model_state and v.shape == model_state[k].shape:
            filtered_state_dict[k] = v
        else:
            print(f"⚠️ Skipping {k}, shape mismatch {v.shape} vs {model_state.get(k,'N/A')}")
    model.load_state_dict(filtered_state_dict, strict=False)
    model.eval()
    return model

model = load_model()

# ---------------- Image Preprocessing ----------------
def preprocess_image(image: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],  # standard ImageNet normalization
                             [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(DEVICE)

# ---------------- Streamlit App ----------------
st.set_page_config(page_title="Glaucoma Detection", page_icon="🩺", layout="wide")
st.title("🩺 Glaucoma Detection App")
st.markdown("Upload retina (fundus) images to check for **glaucoma**.")

uploaded_files = st.file_uploader(
    "Choose images...", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True
)

# ---------------- Session State ----------------
if "all_probs" not in st.session_state:
    st.session_state["all_probs"] = []
if "all_labels" not in st.session_state:
    st.session_state["all_labels"] = []

# ---------------- Process Uploaded Images ----------------
if uploaded_files:
    for uploaded_file in uploaded_files:
        image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, caption=f"📷 Uploaded: {uploaded_file.name}", use_container_width=True)
        with col2:
            st.subheader("🔎 Analysis Results")
            st.write("Processing...")

            # Preprocess and predict
            img_tensor = preprocess_image(image)
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                pred_class = int(probs.argmax())
                confidence = probs[pred_class] * 100

            st.success(f"Prediction: **{CLASS_NAMES[pred_class]}**")
            st.info(f"Confidence: {confidence:.2f}%")

            # Prediction table
            results_df = pd.DataFrame({
                "Class": CLASS_NAMES,
                "Probability (%)": [f"{p*100:.2f}" for p in probs]
            })
            st.dataframe(results_df.style.highlight_max(subset=["Probability (%)"], color="lightgreen"))

            # Bar chart
            fig, ax = plt.subplots()
            bars = ax.bar(CLASS_NAMES, probs*100, color=['#4CAF50','#F44336'])
            ax.set_ylim([0, 100])
            ax.set_ylabel("Probability (%)")
            ax.set_title("Class Probabilities")
            for bar, v in zip(bars, probs*100):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1, f"{v:.1f}%", ha='center')
            st.pyplot(fig)

            # True label input
            true_label = st.selectbox(f"Select true label for {uploaded_file.name}:", CLASS_NAMES,
                                      key=uploaded_file.name)
            st.session_state["all_probs"].append(probs[1])
            st.session_state["all_labels"].append(CLASS_NAMES.index(true_label))

        st.markdown("---")

# ---------------- ROC Curve ----------------
if len(st.session_state["all_labels"]) > 1:
    st.subheader("📈 ROC Curve Across Uploaded Images")
    threshold = st.slider("Adjust confidence threshold for Glaucoma:", 0.0, 1.0, 0.5, 0.01)
    predicted_labels = [1 if p >= threshold else 0 for p in st.session_state["all_probs"]]

    fpr, tpr, _ = roc_curve(st.session_state["all_labels"], st.session_state["all_probs"])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    ax.plot([0,1],[0,1], color="gray", lw=2, linestyle="--")
    ax.set_xlim([0,1])
    ax.set_ylim([0,1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve (Threshold = {threshold:.2f})")
    ax.legend(loc="lower right")
    st.pyplot(fig)
