# train.py
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, accuracy_score
from src.data_loader import GlaucomaDataset, get_transforms

# ---------------- CONFIG ----------------
BATCH_SIZE = 16
IMG_SIZE = 128
EPOCHS = 25
NUM_CLASSES = 2
LEARNING_RATE = 1e-4
PATIENCE = 7
STAGE = int(os.environ.get("STAGE", 1))  # 1=Stage1, 2=Stage2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE} | Stage: {STAGE}")

# ---------------- PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LABELS_CSV = DATA_DIR / "labels_with_refuge.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "glaucoma_mobilenet_all.pth"
MODEL_DIR.mkdir(exist_ok=True)

# ---------------- LOAD DATA ----------------
if not LABELS_CSV.exists():
    raise FileNotFoundError(f"{LABELS_CSV} not found. Prepare merged datasets CSV first.")

df = pd.read_csv(LABELS_CSV)

# ---------------- HANDLE REFUGE PSEUDO-LABELS ----------------
def assign_refuge_pseudo_labels(df, model=None):
    refuge_mask = df['dataset'].str.lower() == 'refuge'
    refuge_df = df[refuge_mask].copy()

    if STAGE == 1:
        df.loc[refuge_mask, 'label_name'] = np.random.choice(['Normal','Glaucoma'], size=len(refuge_df))
        return df
    elif STAGE == 2 and model is not None:
        val_tf = get_transforms(img_size=IMG_SIZE)[1]
        dataset = GlaucomaDataset(refuge_df, transform=val_tf, ignore_na=False)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        model.eval()
        preds = []
        with torch.no_grad():
            for imgs, _ in tqdm(loader, desc="REFUGE pseudo-labels"):
                imgs = imgs.to(DEVICE)
                outputs = model(imgs)
                predicted = torch.argmax(outputs, dim=1)
                preds.extend(predicted.cpu().numpy())
        refuge_df['label_name'] = ['Glaucoma' if p==1 else 'Normal' for p in preds]
        df.update(refuge_df)
        return df

# ---------------- SPLIT DATA ----------------
df = assign_refuge_pseudo_labels(df, model=None if STAGE==1 else None)

train_df = df[(df['split']=='train') & df['label_name'].notna()].reset_index(drop=True)
val_df   = df[(df['split']=='val') & df['label_name'].notna()].reset_index(drop=True)
test_df  = df[(df['split']=='test') & df['label_name'].notna()].reset_index(drop=True)

train_tf, val_tf = get_transforms(img_size=IMG_SIZE)
train_dataset = GlaucomaDataset(train_df, transform=train_tf)
val_dataset   = GlaucomaDataset(val_df, transform=val_tf)
test_dataset  = GlaucomaDataset(test_df, transform=val_tf)

# ---------------- WEIGHTED SAMPLER ----------------
train_labels = [label for _, label in train_dataset]
class_counts = np.bincount(train_labels)
weights = [1.0 / class_counts[label] for label in train_labels]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ Dataset sizes | Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# ---------------- MODEL ----------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, NUM_CLASSES)
)
model = model.to(DEVICE)

if STAGE == 2 and MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"🔁 Loaded pre-trained model from {MODEL_PATH}")

# ---------------- LOSS & OPTIMIZER ----------------
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor([class_counts.sum()/c for c in class_counts], dtype=torch.float32).to(DEVICE),
    label_smoothing=0.1
)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.cuda.amp.GradScaler()

# ---------------- METRIC FUNCTION ----------------
def compute_metrics(labels, preds, probs):
    labels, preds, probs = np.array(labels), np.array(preds), np.array(probs)
    if len(labels)==0: return 0,0,0,0,0
    cm = confusion_matrix(labels, preds, labels=[0,1])
    TN, FP, FN, TP = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)
    accuracy = accuracy_score(labels, preds)
    sensitivity = TP/(TP+FN) if (TP+FN)>0 else 0
    specificity = TN/(TN+FP) if (TN+FP)>0 else 0
    f1 = f1_score(labels, preds, zero_division=0)
    auc = roc_auc_score(labels, probs) if len(np.unique(labels))>1 else 0
    return accuracy, sensitivity, specificity, f1, auc

# ---------------- TRAIN LOOP ----------------
best_val_auc = 0
epochs_no_improve = 0

for epoch in range(EPOCHS):
    print(f"\n==== Epoch [{epoch+1}/{EPOCHS}] ====")
    model.train()
    running_loss, correct, total = 0,0,0
    for images, labels in tqdm(train_loader, desc="Training", leave=False):
        mask = labels != -1
        if mask.sum()==0: continue
        images, labels = images[mask].to(DEVICE), labels[mask].to(DEVICE)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss/total
    train_acc = correct/total*100

    # --- Validation ---
    model.eval()
    val_loss, val_correct, val_total = 0,0,0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in val_loader:
            mask = labels != -1
            if mask.sum()==0: continue
            images, labels = images[mask].to(DEVICE), labels[mask].to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()*images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += (predicted==labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy())

    val_loss /= val_total
    val_acc = val_correct/val_total*100
    val_metrics = compute_metrics(all_labels, all_preds, all_probs)
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
          f"Sens: {val_metrics[1]:.4f} | Spec: {val_metrics[2]:.4f} | F1: {val_metrics[3]:.4f} | AUC: {val_metrics[4]:.4f}")

    scheduler.step()

    # Early stopping
    if val_metrics[4] > best_val_auc:
        best_val_auc = val_metrics[4]
        epochs_no_improve = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print("✅ Saved best model")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print("⚠️ Early stopping triggered!")
            break

# ---------------- TEST ----------------
model.eval()
all_labels, all_preds, all_probs = [], [], []
with torch.no_grad():
    for images, labels in test_loader:
        mask = labels != -1
        if mask.sum()==0: continue
        images, labels = images[mask].to(DEVICE), labels[mask].to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy())

test_metrics = compute_metrics(all_labels, all_preds, all_probs)
print(f"\n✅ Test Metrics | Acc: {test_metrics[0]:.4f} | Sens: {test_metrics[1]:.4f} | "
      f"Spec: {test_metrics[2]:.4f} | F1: {test_metrics[3]:.4f} | AUC: {test_metrics[4]:.4f}")
