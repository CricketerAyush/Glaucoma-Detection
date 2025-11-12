import torch
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from data_loader import GlaucomaDataset, get_transforms
from train_mobilenet import build_mobilenet_model
from torch.utils.data import DataLoader

# ---------------- CONFIG ----------------
MODEL_PATH = "models/best_model.pth"
BATCH_SIZE = 32
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Load trained model ----------------
model = build_mobilenet_model(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ---------------- Load REFUGE images ----------------
labels_csv = Path(__file__).resolve().parent.parent / "data" / "labels.csv"
df = pd.read_csv(labels_csv)
refuge_df = df[df['label_name'].isna()].reset_index(drop=True)

if refuge_df.empty:
    raise ValueError("No unlabeled REFUGE data found!")

_, val_tf = get_transforms(IMG_SIZE)
refuge_dataset = GlaucomaDataset(refuge_df, transform=val_tf, ignore_na=False)
refuge_loader = DataLoader(refuge_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- Inference ----------------
predictions, probs = [], []

with torch.no_grad():
    for images, _ in tqdm(refuge_loader, desc="Classifying REFUGE"):
        images = images.to(device)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probabilities, dim=1)

        probs.extend(probabilities[:, 1].cpu().numpy())  # glaucoma probability
        predictions.extend(preds.cpu().numpy())

# ---------------- Save REFUGE predictions ----------------
refuge_df["label_name"] = ["Glaucoma" if p == 1 else "Normal" for p in predictions]
refuge_df["glaucoma_prob"] = probs

save_path = Path(__file__).resolve().parent.parent / "data" / "refuge_predictions.csv"
refuge_df.to_csv(save_path, index=False)
print(f"✅ Saved REFUGE predictions to {save_path}")
