# check_labels_count.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load labels.csv
df = pd.read_csv("data/labels.csv")

# Total images
total_images = len(df)
print(f"✅ Total images: {total_images}\n")

# Preview CSV
print("📄 Preview of CSV:")
print(df.head(), "\n")

# Unique datasets
datasets = df['dataset'].unique()
print("🗂 Datasets in CSV:", datasets, "\n")

# Image counts per dataset
print("📊 Image counts per dataset:")
print(df['dataset'].value_counts(), "\n")

# Label distribution per dataset with percentages and pie charts
print("📈 Label distribution per dataset (0=Normal, 1=Glaucoma):")
dataset_label_counts = {}
for ds in datasets:
    ds_df = df[df['dataset'] == ds]
    counts = ds_df['label'].value_counts()
    dataset_label_counts[ds] = [counts.get(0, 0), counts.get(1, 0)]
    total = len(ds_df)
    print(f"\n{ds}:")
    for label in [0, 1]:
        count = counts.get(label, 0)
        percent = (count / total) * 100
        print(f"  Label {label}: {count} ({percent:.2f}%)")

    # Pie chart
    plt.figure(figsize=(5, 5))
    labels = ['Normal', 'Glaucoma']
    sizes = [counts.get(0, 0), counts.get(1, 0)]
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff6666'])
    plt.title(f"{ds} Label Distribution")
    plt.show()

# Overall label distribution with percentages
print("\n🧮 Overall label distribution (0=Normal, 1=Glaucoma):")
overall_counts = df['label'].value_counts()
for label in [0, 1]:
    count = overall_counts.get(label, 0)
    percent = (count / total_images) * 100
    print(f"  Label {label}: {count} ({percent:.2f}%)")

# Overall pie chart
plt.figure(figsize=(6, 6))
labels = ['Normal', 'Glaucoma']
sizes = [overall_counts.get(0, 0), overall_counts.get(1, 0)]
plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff6666'])
plt.title("Overall Label Distribution")
plt.show()

# ------------------------------
# Bar chart comparing all datasets
# ------------------------------
labels = ['Normal', 'Glaucoma']
x = np.arange(len(datasets))  # the label locations
width = 0.35  # bar width

normal_counts = [dataset_label_counts[ds][0] for ds in datasets]
glaucoma_counts = [dataset_label_counts[ds][1] for ds in datasets]

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, normal_counts, width, label='Normal', color='#66b3ff')
rects2 = ax.bar(x + width/2, glaucoma_counts, width, label='Glaucoma', color='#ff6666')

ax.set_xlabel('Dataset')
ax.set_ylabel('Number of Images')
ax.set_title('Label Distribution Across Datasets')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.legend()

# Add counts on top of bars
for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

plt.show()
