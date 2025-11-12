import os
import shutil
import pandas as pd

# Paths
images_folder = r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\Database\Images"
labels_file = r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\ACRIMA\Database\labels.csv"

# Load labels
df = pd.read_csv(labels_file)  # Make sure it has columns: 'Image', 'Label'

# Create folders if they don't exist
for cls in ["Normal", "Glaucoma"]:
    os.makedirs(os.path.join(images_folder, cls), exist_ok=True)

# Move images to respective folders
for _, row in df.iterrows():
    img_name = row['Image']
    label = row['Label']
    src_path = os.path.join(images_folder, img_name)
    dst_path = os.path.join(images_folder, label, img_name)
    if os.path.exists(src_path):
        shutil.move(src_path, dst_path)

print("✅ ACRIMA images sorted into Normal and Glaucoma folders.")
