# inference.py
import os
import torch
from torchvision import models
from src.data_loader import get_transforms  # updated module
import cv2
import matplotlib.pyplot as plt

# ---------------- Config ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 128
NUM_CLASSES = 2
MODEL_PATH = "models/glaucoma_mobilenet_best.pth"  # path to trained model
CLASS_NAMES = ["Normal", "Glaucoma"]

# ---------------- Load Model ----------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = torch.nn.Linear(model.last_channel, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()
print(f"✅ Model loaded from {MODEL_PATH}")

# ---------------- Preprocessing ----------------
val_transform = get_transforms(img_size=IMG_SIZE)[1]  # validation transform

def preprocess_image(img_path):
    """Load an image and apply validation transforms."""
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = val_transform(image=image)["image"]
    return image.unsqueeze(0).to(DEVICE)  # add batch dimension

# ---------------- Inference Function ----------------
def predict(img_path):
    """Predict class and confidence for a single image."""
    image_tensor = preprocess_image(img_path)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    return CLASS_NAMES[pred_class], confidence

# ---------------- Run Inference ----------------
if __name__ == "__main__":
    # Example image
    test_image = "data/test/your_image.jpg"  # replace with actual image path
    label, conf = predict(test_image)
    print(f"Predicted: {label} | Confidence: {conf*100:.2f}%")

    # Optional: visualize
    img = cv2.cvtColor(cv2.imread(test_image), cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(f"Prediction: {label} ({conf*100:.2f}%)")
    plt.axis("off")
    plt.show()
