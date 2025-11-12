import os
import pandas as pd
import shutil
from glob import glob
from sklearn.model_selection import train_test_split

# ----------------------------
# CONFIG: Dataset paths
# ----------------------------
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
        "Train Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\images",
        "Val Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\images",
        "Test Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\images",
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

image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

# ---------------------------- Functions ----------------------------
def collect_images(folder):
    files = []
    for ext in image_extensions:
        files.extend(glob(os.path.join(folder, f"*{ext}")))
    return files

def generate_labels_csv():
    data = []
    for dataset_name, splits in dataset_paths.items():
        for split_label, folder in splits.items():
            if not os.path.exists(folder):
                print(f"[WARN] Folder not found: {folder}")
                continue
            label = 1 if "Glaucoma" in split_label else 0
            split = split_label.split()[0].lower()  # train/test/val
            images = collect_images(folder)
            for img_path in images:
                data.append({
                    "image_path": os.path.abspath(img_path),  # full path
                    "label": label,
                    "split": split,
                    "dataset": dataset_name
                })
    df = pd.DataFrame(data)
    df.to_csv("labels_full.csv", index=False)
    print(f"[INFO] Total images collected: {len(df)}")
    return df

# ---------------------------- Main ----------------------------
if __name__ == "__main__":
    df = generate_labels_csv()
    print(df.head())