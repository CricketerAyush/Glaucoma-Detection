import os
from tabulate import tabulate

# Define dataset paths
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
        "Train Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\train\mask",
        "Val Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\images",
        "Val Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\val\mask",
        "Test Images": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\images",
        "Test Mask": r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\raw\REFUGE\REFUGE2\test\mask",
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

# Allowed image extensions
image_exts = (".jpg", ".jpeg", ".png", ".bmp")

# Table to store results
table = []

for dataset, splits in dataset_paths.items():
    # Aggregate counts per split type
    split_counts = {}
    for split_name, path in splits.items():
        if os.path.exists(path):
            count = sum(f.lower().endswith(image_exts) for f in os.listdir(path))
        else:
            count = 0

        # Determine class
        if "normal" in split_name.lower():
            cls = "Normal"
        elif "glaucoma" in split_name.lower():
            cls = "Glaucoma"
        elif "mask" in split_name.lower():
            cls = "Normal"  # masks counted as "Normal"
        else:
            cls = "Glaucoma"

        # Extract main split type (Train/Test/Val/All)
        main_split = split_name.split()[0] if " " in split_name else split_name

        if main_split not in split_counts:
            split_counts[main_split] = {"Normal": 0, "Glaucoma": 0}

        split_counts[main_split][cls] += count

    # Append to table
    for main_split, counts in split_counts.items():
        normal = counts["Normal"]
        glaucoma = counts["Glaucoma"]
        table.append([dataset, main_split, normal, glaucoma, normal + glaucoma])

# Print table
print(tabulate(table, headers=["Dataset", "Split", "Normal", "Glaucoma", "Total"], tablefmt="fancy_grid"))
