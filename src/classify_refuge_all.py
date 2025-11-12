# classify_refuge_all.py
import torch
import pandas as pd
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from data_loader import GlaucomaDataset, get_transforms
from train_mobilenet import build_mobilenet_model
import numpy as np

# ---------------- CONFIG ----------------
MODEL_PATH = "models/best_model.pth"
BATCH_SIZE = 32
IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

# ---------------- Load trained model ----------------
model = build_mobilenet_model(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ---------------- Load labels CSV ----------------
labels_csv = Path(__file__).resolve().parent.parent / "data" / "labels_with_refuge.csv"
if not labels_csv.exists():
    raise FileNotFoundError(f"{labels_csv} not found. Run merge_datasets.py first.")

df = pd.read_csv(labels_csv)

# ---------------- Select unlabeled REFUGE images ----------------
refuge_df = df[df['label_name'].isna()].reset_index(drop=True)
if refuge_df.empty:
    print("✅ No unlabeled REFUGE images found. Skipping inference.")
else:
    # Ensure mask_path exists
    if 'mask_path' not in refuge_df.columns:
        refuge_df['mask_path'] = None

    _, val_tf = get_transforms(IMG_SIZE)
    refuge_dataset = GlaucomaDataset(refuge_df, transform=val_tf, ignore_na=False)
    refuge_loader = DataLoader(refuge_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ---------------- Inference ----------------
    predictions, probs = [], []

    with torch.no_grad():
        for images, _ in tqdm(refuge_loader, desc="Classifying REFUGE images"):
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probabilities, dim=1)

            probs.extend(probabilities[:, 1].cpu().numpy())
            predictions.extend(preds.cpu().numpy())

    # ---------------- Save predicted labels ----------------
    refuge_df["label_name"] = ["Glaucoma" if p == 1 else "Normal" for p in predictions]
    refuge_df["glaucoma_prob"] = probs

    # Save predictions to separate CSV (optional)
    save_path = Path(__file__).resolve().parent.parent / "data" / "refuge_predictions.csv"
    refuge_df.to_csv(save_path, index=False)
    print(f"✅ REFUGE predictions saved to {save_path}")
    print(refuge_df["label_name"].value_counts())
    print(f"Mean Glaucoma probability: {np.mean(probs):.4f}")

    # ---------------- Merge back into main labels CSV ----------------
    df.update(refuge_df)
    df.to_csv(labels_csv, index=False)
    print(f"✅ Updated labels_with_refuge.csv with REFUGE predictions: {labels_csv}")
