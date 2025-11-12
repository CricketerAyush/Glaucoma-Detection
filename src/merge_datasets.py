# src/merge_datasets.py
import os
import pandas as pd
from pathlib import Path

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

dataset_paths = {
    "ACRIMA": {
        "Train Glaucoma": os.path.join(RAW_DIR, "ACRIMA", "train", "Glaucoma"),
        "Train Normal": os.path.join(RAW_DIR, "ACRIMA", "train", "Normal"),
        "Test Glaucoma": os.path.join(RAW_DIR, "ACRIMA", "test", "Glaucoma"),
        "Test Normal": os.path.join(RAW_DIR, "ACRIMA", "test", "Normal"),
    },
    "DRISHTI-GS": {
        "Train Glaucoma": os.path.join(RAW_DIR, "DRISHTI-GS", "Drishti (Training-20211018T055246Z-001)", "Training", "Images", "GLAUCOMA"),
        "Train Normal": os.path.join(RAW_DIR, "DRISHTI-GS", "Drishti (Training-20211018T055246Z-001)", "Training", "Images", "NORMAL"),
        "Test Glaucoma": os.path.join(RAW_DIR, "DRISHTI-GS", "Drishti (Test-20211018T060000Z-001)", "Test", "Images", "glaucoma"),
        "Test Normal": os.path.join(RAW_DIR, "DRISHTI-GS", "Drishti (Test-20211018T060000Z-001)", "Test", "Images", "normal"),
    },
    "REFUGE": {
        "train": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "train", "images"),
        "train_mask": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "train", "mask"),
        "val": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "val", "images"),
        "val_mask": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "val", "mask"),
        "test": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "test", "images"),
        "test_mask": os.path.join(RAW_DIR, "REFUGE", "REFUGE2", "test", "mask"),
    },
    "RIM-ONE Partitioned by Hospital": {
        "Train Glaucoma": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_by_hospital", "training_set", "glaucoma"),
        "Train Normal": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_by_hospital", "training_set", "normal"),
        "Test Glaucoma": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_by_hospital", "test_set", "glaucoma"),
        "Test Normal": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_by_hospital", "test_set", "normal"),
    },
    "RIM-ONE Partitioned Randomly": {
        "Train Glaucoma": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_randomly", "training_set", "glaucoma"),
        "Train Normal": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_randomly", "training_set", "normal"),
        "Test Glaucoma": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_randomly", "test_set", "glaucoma"),
        "Test Normal": os.path.join(RAW_DIR, "RIM-ONE", "partitioned_randomly", "test_set", "normal"),
    },
}

# ---------------- Helper to collect images ----------------
def collect_images(folder, dataset_name, label=None, split=None, mask_folder=None):
    rows = []
    if not os.path.exists(folder):
        print(f"⚠️ Folder missing: {folder}")
        return rows
    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            img_path = os.path.join(folder, f)
            mask_path = os.path.join(mask_folder, f) if mask_folder and os.path.exists(os.path.join(mask_folder, f)) else None
            rows.append({
                "dataset": dataset_name,
                "image_path": img_path,
                "mask_path": mask_path,
                "label_name": label,
                "split": split
            })
    return rows

# ---------------- Build combined DataFrame ----------------
def build_combined_df():
    rows = []

    # Merge ACRIMA, DRISHTI-GS, RIM-ONE
    for dataset_name in ["ACRIMA", "DRISHTI-GS", "RIM-ONE Partitioned by Hospital", "RIM-ONE Partitioned Randomly"]:
        for key, folder in dataset_paths[dataset_name].items():
            split = "train" if "train" in key.lower() else "test"
            label = "Glaucoma" if "glaucoma" in key.lower() else "Normal"
            rows.extend(collect_images(folder, dataset_name, label, split))

    # Merge REFUGE (keep label as NA for inference)
    for split_key, img_key, mask_key in [
        ("train", "train_images", "train_mask"),
        ("val", "val_images", "val_mask"),
        ("test", "test_images", "test_mask")
    ]:
        img_folder = dataset_paths["REFUGE"].get(img_key)
        mask_folder = dataset_paths["REFUGE"].get(mask_key)
        for f in Path(img_folder).rglob("*"):
            if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                img_path = str(f)
                mask_path = str(Path(mask_folder)/f.name) if mask_folder and (Path(mask_folder)/f.name).exists() else None
                rows.append({
                    "dataset": "REFUGE",
                    "image_path": img_path,
                    "mask_path": mask_path,
                    "label_name": pd.NA,
                    "split": split_key
                })

    if not rows:
        raise ValueError("No images found! Check dataset paths.")

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Total images collected: {len(df)}")
    print(df['split'].value_counts())
    print(df['label_name'].value_counts(dropna=False))
    print(df.groupby(['dataset','split','label_name']).size())
    return df

if __name__ == "__main__":
    df = build_combined_df()
    save_path = os.path.join(os.path.dirname(__file__), "..", "data", "labels_with_refuge.csv")
    df.to_csv(save_path, index=False)
    print(f"✅ Combined CSV saved at: {save_path}")
