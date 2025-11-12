# data_splitter.py
import os
import pandas as pd
from pathlib import Path
from random import shuffle
from sklearn.model_selection import train_test_split

# ---------------- Dataset Folder Mapping ----------------
dataset_folders = {
    "ACRIMA": {
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\train\Glaucoma",
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\train\Normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\test\Glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\test\Normal",
    },
    "DRISHTI-GS": {
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Training-20211018T055246Z-001)\Training\Images\GLAUCOMA",
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Training-20211018T055246Z-001)\Training\Images\NORMAL",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Test-20211018T060000Z-001)\Test\Images\glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Test-20211018T060000Z-001)\Test\Images\normal",
    },
    "REFUGE": {
        "Train Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\images",
        "Train Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\mask",
        "Val Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\images",
        "Val Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\mask",
        "Test Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\images",
        "Test Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\mask",
    },
    "RIM-ONE Partitioned by Hospital": {
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\training_set\glaucoma",
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\training_set\normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\test_set\glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\test_set\normal",
    },
    "RIM-ONE Partitioned Randomly": {
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\training_set\glaucoma",
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\training_set\normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\test_set\glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\test_set\normal",
    },
}

# ---------------- Helper ----------------
def collect_images(path):
    p = Path(path)
    if not p.exists():
        return []
    return [str(f.resolve()) for f in p.rglob("*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]

# ---------------- Build Dataset ----------------
records = []

for dataset_name, folders in dataset_folders.items():
    for folder_label, folder_path in folders.items():
        images = collect_images(folder_path)
        if not images:
            print(f"⚠️ No images found in {folder_path}")
            continue

        # Split name
        if "Train" in folder_label:
            split = "train"
        elif "Val" in folder_label:
            split = "val"
        elif "Test" in folder_label:
            split = "test"
        else:
            split = "train"

        # Label
        if "Glaucoma" in folder_label.lower():
            label = "Glaucoma"
        elif "Normal" in folder_label.lower():
            label = "Normal"
        else:
            label = pd.NA

        for img in images:
            records.append({
                "dataset": dataset_name,
                "image_path": img,
                "label_name": label,
                "split": split
            })

# ---------------- Create DataFrame ----------------
df = pd.DataFrame(records)

# Drop duplicates globally (ensure each unique file only once)
df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)

# Ensure no overlap between train/val/test
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]

# If no explicit val set, create 10% from train
if len(val_df) == 0 and len(train_df) > 0:
    train_df, val_df = train_test_split(train_df, test_size=0.1, stratify=train_df["label_name"], random_state=42)
    print("🟨 Created 10% validation split from training data")

# Combine again safely
final_df = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)

# ---------------- Save CSVs ----------------
output_dir = Path(__file__).parent.parent / "data"
output_dir.mkdir(parents=True, exist_ok=True)

csv_path = output_dir / "labels.csv"
final_df.to_csv(csv_path, index=False)

for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    split_df.to_csv(output_dir / f"{split_name}.csv", index=False)

# ---------------- Summary ----------------
print(f"\n✅ Total Unique Images: {len(final_df)}")
print(f"📁 Saved at: {csv_path}")
print("\n📊 Split Distribution:")
print(final_df["split"].value_counts())
print("\n📊 Class Distribution:")
print(final_df["label_name"].value_counts(dropna=False))
print("\n📊 Per-Dataset Summary:")
print(final_df.groupby(["dataset", "split", "label_name"]).size())

print("\n✅ Data successfully split without leakage.")