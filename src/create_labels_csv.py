# create_labels_csv.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
CSV_OUTPUT = r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\labels_all_datasets.csv"
image_exts = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------- DATASET PATHS ----------------
dataset_paths = {
    "ACRIMA": {
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\test\Glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\test\Normal",
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\train\Glaucoma",
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\train\Normal",
    },
    "DRISHTI-GS": {
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Training-20211018T055246Z-001)\Training\Images\NORMAL",
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Training-20211018T055246Z-001)\Training\Images\GLAUCOMA",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Test-20211018T060000Z-001)\Test\Images\normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\DRISHTI-GS\Drishti (Test-20211018T060000Z-001)\Test\Images\glaucoma",
    },
    "REFUGE": {
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\Normal",
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\Glaucoma",
        "Val Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\Normal",
        "Val Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\Glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\Normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\Glaucoma",
    },
    "RIM-ONE Partitioned by Hospital": {
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\training_set\normal",
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\training_set\glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\test_set\normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_by_hospital\test_set\glaucoma",
    },
    "RIM-ONE Partitioned Randomly": {
        "Train Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\training_set\normal",
        "Train Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\training_set\glaucoma",
        "Test Normal": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\test_set\normal",
        "Test Glaucoma": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\RIM-ONE\partitioned_randomly\test_set\glaucoma",
    }
}

# ---------------- COLLECT ALL IMAGES ----------------
rows = []

# --- Other datasets ---
for dataset in ["ACRIMA", "DRISHTI-GS", "RIM-ONE Partitioned by Hospital", "RIM-ONE Partitioned Randomly"]:
    for split_name, path in dataset_paths[dataset].items():
        if not os.path.exists(path):
            print(f"⚠️ Path does not exist: {path}")
            continue
        split_lower = split_name.lower()
        label = "Glaucoma" if "glaucoma" in split_lower else "Normal"
        for f in os.listdir(path):
            if f.lower().endswith(image_exts):
                rows.append({
                    "dataset": dataset,
                    "label_name": label,
                    "image_path": os.path.join(path, f),
                    "split": "train" if "train" in split_lower else "test"
                })

# --- REFUGE (Normal/Glaucoma folders) ---
for split in ["Train", "Val", "Test"]:
    for label in ["Normal", "Glaucoma"]:
        path = dataset_paths["REFUGE"][f"{split} {label}"]
        if not os.path.exists(path):
            print(f"⚠️ REFUGE {split} {label} path missing")
            continue
        for f in os.listdir(path):
            if f.lower().endswith(image_exts):
                rows.append({
                    "dataset": "REFUGE",
                    "label_name": label,
                    "image_path": os.path.join(path, f),
                    "split": split.lower()   # <-- assign split here
                })


# ---------------- CREATE DATAFRAME ----------------
df = pd.DataFrame(rows)
print(f"✅ Total images: {len(df)}")
print(df['label_name'].value_counts())
print(df['split'].value_counts())

# ---------------- SAVE CSV ----------------
df.to_csv(CSV_OUTPUT, index=False)
print(f"✅ CSV created with original splits preserved: {CSV_OUTPUT}")
print(df.groupby(['split', 'label_name']).size())