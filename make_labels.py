# src/make_labels.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import xml.etree.ElementTree as ET

# ------------------------------
# Paths
# ------------------------------
DATA_DIR = os.path.join(os.getcwd(), "data", "raw")
OUTPUT_DIR = os.path.join(os.getcwd(), "data")
ALL_LABELS_CSV = os.path.join(OUTPUT_DIR, "labels.csv")
TRAIN_CSV = os.path.join(OUTPUT_DIR, "train.csv")
VAL_CSV = os.path.join(OUTPUT_DIR, "val.csv")
TEST_CSV = os.path.join(OUTPUT_DIR, "test.csv")

# ------------------------------
# Label Mapping
# ------------------------------
LABEL_MAP = {
    "glaucoma": 1,
    "normal": 0
}

# ------------------------------
# Helper Functions
# ------------------------------
def detect_label_column(df):
    """Detect which column contains labels"""
    for col in df.columns:
        col_vals = df[col].astype(str).str.lower().unique()
        if any(v in LABEL_MAP for v in col_vals):
            return col
    return df.columns[1]  # fallback

def detect_image_column(df):
    """Detect which column contains image filenames"""
    for col in df.columns:
        if df[col].astype(str).str.lower().str.endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")).any():
            return col
    return df.columns[0]  # fallback

def parse_refuge_xml(xml_folder, images_folder):
    """Parse REFUGE XML files to extract image paths and labels"""
    entries = []
    for xml_file in os.listdir(xml_folder):
        if not xml_file.lower().endswith(".xml"):
            continue
        xml_path = os.path.join(xml_folder, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        image_id = root.findtext('ImageID') or os.path.splitext(xml_file)[0]
        label_str = (root.findtext('Glaucoma') or "").lower()
        if label_str in LABEL_MAP:
            img_path = os.path.join(images_folder, image_id + ".jpg")
            if os.path.exists(img_path):
                entries.append({
                    "dataset": "REFUGE",
                    "image_path": os.path.abspath(img_path),
                    "label": LABEL_MAP[label_str]
                })
            else:
                print(f"⚠ Missing REFUGE image: {img_path}")
    return entries

# ------------------------------
# Collect all image entries
# ------------------------------
all_entries = []

for dataset_name in os.listdir(DATA_DIR):
    dataset_path = os.path.join(DATA_DIR, dataset_name)
    if not os.path.isdir(dataset_path):
        continue

    # ----- ACRIMA -----
    if "acrima" in dataset_name.lower():
        csv_file = os.path.join(dataset_path, "ACRIMA_database.csv")
        if not os.path.exists(csv_file):
            csv_file = os.path.join(dataset_path, "labels.txt")
        if os.path.exists(csv_file):
            df_csv = pd.read_csv(csv_file)
            label_col = detect_label_column(df_csv)
            image_col = detect_image_column(df_csv)
            images_folder = os.path.join(dataset_path, "Images")
            for _, row in df_csv.iterrows():
                label_str = str(row[label_col]).lower()
                if label_str not in LABEL_MAP:
                    continue
                img_path = os.path.join(images_folder, str(row[image_col]))
                if os.path.exists(img_path):
                    all_entries.append({
                        "dataset": dataset_name,
                        "image_path": os.path.abspath(img_path),
                        "label": LABEL_MAP[label_str]
                    })
                else:
                    print(f"⚠ Missing ACRIMA image: {img_path}")
        else:
            print(f"⚠ ACRIMA CSV not found in {dataset_path}")
        continue

    # ----- REFUGE -----
    if "refuge" in dataset_name.lower():
        csv_file = os.path.join(dataset_path, "REFUGE_annotations.csv")
        xml_folder = os.path.join(dataset_path, "annotations")
        images_folder = os.path.join(dataset_path, "images")
        if os.path.exists(csv_file):
            df_csv = pd.read_csv(csv_file)
            label_col = detect_label_column(df_csv)
            image_col = detect_image_column(df_csv)
            for _, row in df_csv.iterrows():
                label_str = str(row[label_col]).lower()
                if label_str not in LABEL_MAP:
                    continue
                img_path = os.path.join(images_folder, str(row[image_col]))
                if os.path.exists(img_path):
                    all_entries.append({
                        "dataset": dataset_name,
                        "image_path": os.path.abspath(img_path),
                        "label": LABEL_MAP[label_str]
                    })
                else:
                    print(f"⚠ Missing REFUGE image: {img_path}")
        elif os.path.exists(xml_folder):
            xml_entries = parse_refuge_xml(xml_folder, images_folder)
            all_entries.extend(xml_entries)
        else:
            print(f"⚠ REFUGE CSV/XML not found in {dataset_path}")
        continue

    # ----- DRISHTI-GS & RIM-ONE -----
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if not file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                continue
            folder_name = os.path.basename(root).lower()
            label = None
            for key, val in LABEL_MAP.items():
                if key in folder_name:
                    label = val
                    break
            if label is None:
                print(f"⚠ Skipped (no label found): {os.path.join(root, file)}")
                continue
            all_entries.append({
                "dataset": dataset_name,
                "image_path": os.path.abspath(os.path.join(root, file)),
                "label": label
            })

# ------------------------------
# Save full CSV
# ------------------------------
if all_entries:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.DataFrame(all_entries)
    df.to_csv(ALL_LABELS_CSV, index=False)
    print(f"✅ Saved {len(all_entries)} entries to {ALL_LABELS_CSV}")
else:
    print("❌ No labeled images found.")
    exit()

# ------------------------------
# Stratified Train/Val/Test Split
# ------------------------------
train_val_df, test_df = train_test_split(
    df,
    test_size=0.1,
    stratify=df["label"],
    random_state=42
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.1,
    stratify=train_val_df["label"],
    random_state=42
)

# Save splits
train_df.to_csv(TRAIN_CSV, index=False)
val_df.to_csv(VAL_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)

print(f"✅ Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
print(f"✅ Train CSV: {TRAIN_CSV}")
print(f"✅ Val CSV: {VAL_CSV}")
print(f"✅ Test CSV: {TEST_CSV}")
