# data_loader.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision import models
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "labels_with_refuge.csv")

# ---------------- Custom Dataset ----------------
class GlaucomaDataset(Dataset):
    def __init__(self, df, transform=None, ignore_na=True):
        if ignore_na:
            df = df[df['label_name'].notna()]
        self.df = df[df['image_path'].apply(os.path.exists)].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)  # Convert to PIL for torchvision transforms

        if self.transform:
            image = self.transform(image)

        label = 1 if row["label_name"] == "Glaucoma" else 0 if row["label_name"] == "Normal" else -1
        return image, label

# ---------------- Transforms ----------------
def get_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
    ])
    return train_tf, val_tf

# ---------------- REFUGE Pseudo-Labeling ----------------
def classify_refuge(refuge_df, model, batch_size=16, img_size=224):
    if len(refuge_df) == 0:
        return refuge_df

    print(f"✅ Classifying {len(refuge_df)} REFUGE images...")

    model.eval()
    _, val_tf = get_transforms(img_size)
    dataset = GlaucomaDataset(refuge_df, transform=val_tf, ignore_na=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds, probs = [], []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            prob = torch.softmax(outputs, dim=1)[:,1]
            pred = (prob>0.8).long()
            preds.extend(pred.cpu().numpy())
            probs.extend(prob.cpu().numpy())

    refuge_df['label_name'] = ['Glaucoma' if p==1 else 'Normal' for p in preds]
    refuge_df['glaucoma_prob'] = probs
    print("✅ REFUGE classification done.")
    return refuge_df

# ---------------- DataLoaders ----------------
def get_dataloaders(batch_size=16, img_size=224, num_workers=4, include_refuge=True, model=None):
    if not os.path.exists(LABELS_CSV):
        raise FileNotFoundError(f"{LABELS_CSV} not found.")

    df = pd.read_csv(LABELS_CSV)

    # ---------------- REFUGE Pseudo-Labels ----------------
    if include_refuge and model is not None:
        refuge_df = df[df['label_name'].isna()]
        if len(refuge_df)>0:
            classified = classify_refuge(refuge_df, model, batch_size=batch_size, img_size=img_size)
            df.update(classified)

    train_df = df[(df['split']=='train') & df['label_name'].notna()].reset_index(drop=True)
    val_df   = df[(df['split']=='val') & df['label_name'].notna()].reset_index(drop=True)
    test_df  = df[(df['split']=='test') & df['label_name'].notna()].reset_index(drop=True)

    train_tf, val_tf = get_transforms(img_size)

    train_dataset = GlaucomaDataset(train_df, transform=train_tf)
    val_dataset   = GlaucomaDataset(val_df, transform=val_tf)
    test_dataset  = GlaucomaDataset(test_df, transform=val_tf)

    # ---------------- Weighted Sampler ----------------
    train_labels = [label for _, label in train_dataset]
    class_counts = np.bincount(train_labels)
    class_weights = [1.0 / class_counts[label] for label in train_labels]
    sampler = WeightedRandomSampler(class_weights, num_samples=len(class_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # ---------------- Print summary ----------------
    def print_distribution(dataset, name):
        labels = [label for _, label in dataset]
        unique, counts = np.unique(labels, return_counts=True)
        print(f"✅ {name} class distribution: {dict(zip(unique, counts))}")

    print(f"✅ Total images in CSV: {len(df)}")
    print(df['split'].value_counts())
    print_distribution(train_dataset, "Train")
    print_distribution(val_dataset, "Validation")
    print_distribution(test_dataset, "Test")

    return train_loader, val_loader, test_loader
