import os

# Root folder where all datasets are stored
data_root = "C:/Users/ayush/OneDrive/Desktop/vscode/Glaucoma-Detection/glaucoma-project/data/raw"
datasets = ["ACRIMA", "REFUGE", "DRISHTI-GS", "RIM-ONE"]

# Image extensions to look for
image_exts = (".jpg", ".jpeg", ".png", ".bmp")

for d in datasets:
    dataset_path = os.path.join(data_root, d)
    
    if not os.path.exists(dataset_path):
        print(f"❌ {d}: Path not found")
        continue

    img_count = 0
    for root, _, files in os.walk(dataset_path):  # walk through all subfolders
        for f in files:
            if f.lower().endswith(image_exts):
                img_count += 1

    print(f"✅ {d}: {img_count} images found")
