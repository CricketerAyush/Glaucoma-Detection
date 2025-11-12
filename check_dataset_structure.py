import os

# Path to your datasets
data_root = "C:/Users/ayush/OneDrive/Desktop/vscode/Glaucoma-Detection/glaucoma-project/data/raw"
datasets = ["ACRIMA", "REFUGE", "DRISHTI-GS", "RIM-ONE"]

for d in datasets:
    dataset_path = os.path.join(data_root, d)
    print(f"\n📂 {d} structure:")
    for root, dirs, files in os.walk(dataset_path):
        print(f"  {root} -> {len(files)} files, {len(dirs)} dirs")
