import os
from PIL import Image

data_root = "C:/Users/ayush/OneDrive/Desktop/vscode/Glaucoma-Detection/glaucoma-project/data/raw"
datasets = ["RIM-ONE"]  # ACRIMA & REFUGE don’t have direct splits

for d in datasets:
    print(f"\n📂 Checking {d} ...")
    dataset_path = os.path.join(data_root, d)

    for root, dirs, files in os.walk(dataset_path):
        if "glaucoma" in root.lower() or "normal" in root.lower():
            label = "Glaucoma" if "glaucoma" in root.lower() else "Normal"
            count = 0
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif")):
                    count += 1
                    try:
                        img = Image.open(os.path.join(root, file))
                        print(f"{label:8} | {file:30} | {img.size[0]}x{img.size[1]}")
                    except:
                        print(f"⚠️ Could not open: {file}")
            print(f"✅ {label} count in {root}: {count}")
