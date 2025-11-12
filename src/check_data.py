# check_data.py
import os

datasets = ["ACRIMA", "REFUGE", "DRISHTI-GS", "RIM-ONE"]
base_path = "../data/raw"

for d in datasets:
    path = os.path.join(base_path, d, "Images")
    if os.path.exists(path):
        print(d, "contains", len(os.listdir(path)), "files")
    else:
        print(d, "folder not found at", path)
