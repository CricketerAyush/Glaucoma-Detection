import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, accuracy_score
import cv2

# ---------------- CONFIG ----------------
BATCH_SIZE = 8
IMG_SIZE = 128
EPOCHS = 12
NUM_CLASSES = 2
LEARNING_RATE = 5e-5
PATIENCE = 20
ENABLE_GRADCAM = False  # 🔴 Toggle Grad-CAM ON/OFF easily
CSV_PATH = r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\labels_all_datasets.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRADCAM_DIR = "gradcam_results"
os.makedirs(GRADCAM_DIR, exist_ok=True)
print(f"✅ Using device: {DEVICE}")

# ---------------- LOAD DATAFRAME ----------------
df = pd.read_csv(CSV_PATH)
print(f"✅ Total images in CSV: {len(df)}")
print(df['split'].value_counts())
print(df['label_name'].value_counts())

# ---------------- DATASET ----------------
class GlaucomaDataset(Dataset):
    def __init__(self, df, split, transform=None):
        self.df = df[df['split']==split].reset_index(drop=True)
        self.transform = transform
        self.label_map = {"Normal": 0, "Glaucoma": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label_name = row['label_name']
        try:
            image = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color=(0,0,0))
        if self.transform:
            image = self.transform(image)
        label = self.label_map.get(label_name, 0)
        return image, label

# ---------------- TRANSFORMS ----------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ---------------- DATALOADERS ----------------
train_dataset = GlaucomaDataset(df, split="train", transform=train_transform)
val_dataset   = GlaucomaDataset(df, split="val", transform=val_test_transform)
test_dataset  = GlaucomaDataset(df, split="test", transform=val_test_transform)

train_labels = train_dataset.df['label_name'].map({"Normal":0, "Glaucoma":1}).values
class_sample_count = np.array([sum(train_labels==0), sum(train_labels==1)])
weights = 1. / class_sample_count
samples_weights = np.array([weights[t] for t in train_labels])
sampler = WeightedRandomSampler(samples_weights, len(samples_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"✅ Datasets | Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}")

# ---------------- MODEL ----------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
for param in model.features.parameters():
    param.requires_grad = True
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
model = model.to(DEVICE)

# ---------------- LOSS & OPTIMIZER ----------------
label_counts = train_dataset.df['label_name'].value_counts()
class_weights = torch.tensor([label_counts['Normal'], label_counts['Glaucoma']], dtype=torch.float)
class_weights = 1.0 / class_weights
class_weights = class_weights / class_weights.sum()
class_weights = class_weights.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

# ---------------- METRICS ----------------
def compute_metrics(labels, preds, probs):
    cm = confusion_matrix(labels, preds, labels=[0,1])
    TN, FP, FN, TP = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)
    accuracy = accuracy_score(labels, preds)
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    f1 = f1_score(labels, preds) if len(set(labels))>1 else 0
    try:
        auc = roc_auc_score(labels, probs) if len(set(labels))>1 else 0
    except ValueError:
        auc = 0
    return accuracy, sensitivity, specificity, f1, auc

# ---------------- GRAD-CAM FUNCTION ----------------
def gradcam_visualize_multi(model, dataset, epoch, save_dir=GRADCAM_DIR, samples_per_class=1):
    model.eval()
    class_indices = {0:[], 1:[]}
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        if len(class_indices[label]) < samples_per_class:
            class_indices[label].append(idx)
        if all(len(v)==samples_per_class for v in class_indices.values()):
            break

    for cls, indices in class_indices.items():
        for i, idx in enumerate(indices):
            image, label = dataset[idx]
            image_input = image.unsqueeze(0).to(DEVICE)
            image_input.requires_grad = True

            # Hook for Grad-CAM (cleaner version)
            activation = {}
            gradient = {}
            def forward_hook(module, inp, out):
                activation["value"] = out
            def backward_hook(module, grad_in, grad_out):
                gradient["value"] = grad_out[0]

            h1 = model.features[-1].register_forward_hook(forward_hook)
            h2 = model.features[-1].register_full_backward_hook(backward_hook)

            output = model(image_input)
            pred_class = output.argmax(dim=1).item()
            loss = output[0, pred_class]
            model.zero_grad()
            loss.backward()

            act = activation["value"].squeeze(0).detach()
            grad = gradient["value"].squeeze(0).detach()
            pooled_grad = torch.mean(grad, dim=(1,2))
            for j in range(len(pooled_grad)):
                act[j] *= pooled_grad[j]
            heatmap = torch.mean(act, dim=0).cpu().numpy()
            heatmap = np.maximum(heatmap, 0)
            heatmap /= np.max(heatmap)+1e-8

            img = image.permute(1,2,0).cpu().numpy()
            img = (img - img.min())/(img.max()-img.min())
            heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
            heatmap = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
            superimposed_img = np.uint8(255*img)
            superimposed_img = cv2.addWeighted(superimposed_img, 0.6, heatmap, 0.4, 0)
            cls_name = "Normal" if cls==0 else "Glaucoma"
            save_path = os.path.join(save_dir, f"epoch_{epoch}_{cls_name}_{i+1}.jpg")
            cv2.imwrite(save_path, superimposed_img)
            print(f"🧠 Grad-CAM saved: {save_path}")

            h1.remove(); h2.remove()

# ---------------- TRAINING LOOP ----------------
best_val_acc = 0
epochs_no_improve = 0
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total
    train_acc = correct / total * 100
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # --- Validation ---
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy())

    val_loss /= val_total
    val_acc = val_correct / val_total * 100
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    val_accuracy, val_sensitivity, val_specificity, val_f1, val_auc = compute_metrics(all_labels, all_preds, all_probs)
    scheduler.step(val_acc)

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
          f"Sens: {val_sensitivity:.4f} | Spec: {val_specificity:.4f} | "
          f"F1: {val_f1:.4f} | AUC: {val_auc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        epochs_no_improve = 0
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), "models/glaucoma_mobilenet_best.pth")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print("⚠️ Early stopping triggered!")
            break

    # ---------------- Grad-CAM (optional) ----------------
    if ENABLE_GRADCAM:
        gradcam_visualize_multi(model, val_dataset, epoch+1, samples_per_class=2)

# ---------------- TEST EVALUATION ----------------
model.eval()
all_labels, all_preds, all_probs = [], [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(torch.softmax(outputs, dim=1)[:,1].cpu().numpy())

test_accuracy, test_sensitivity, test_specificity, test_f1, test_auc = compute_metrics(all_labels, all_preds, all_probs)
print(f"\n✅ Test Metrics | Acc: {test_accuracy:.4f} | Sens: {test_sensitivity:.4f} | "
      f"Spec: {test_specificity:.4f} | F1: {test_f1:.4f} | AUC: {test_auc:.4f}")

# ---------------- PLOT ----------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(range(1,len(train_losses)+1), train_losses, label="Train Loss")
plt.plot(range(1,len(val_losses)+1), val_losses, label="Val Loss")
plt.xlabel("Epochs"); plt.ylabel("Loss"); plt.title("Loss Curve"); plt.legend()

plt.subplot(1,2,2)
plt.plot(range(1,len(train_accs)+1), train_accs, label="Train Acc")
plt.plot(range(1,len(val_accs)+1), val_accs, label="Val Acc")
plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.title("Accuracy Curve"); plt.legend()
plt.tight_layout()
plt.show()
