import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image, UnidentifiedImageError
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import cv2

# ---------------- CONFIG ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 128
BATCH_SIZE = 8
NUM_CLASSES = 2
LR = 1e-4
EPOCHS = 3
MAX_ITER = 5

MODEL_PATH = r"models/glaucoma_mobilenet_best.pth"
CSV_PATH = r"C:\Users\ayush\OneDrive\Desktop\vscode\Glaucoma-Detection\glaucoma-project\data\labels_all_datasets.csv"

print(f"✅ Using device: {DEVICE}")

# ---------------- DATASET ----------------
class GlaucomaDataset(Dataset):
    def __init__(self, df, split, transform=None):
        self.df = df[df['split'] == split].reset_index(drop=True)
        self.transform = transform
        self.label_map = {"Normal": 0, "Glaucoma": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label_name = row['label_name']
        try:
            image = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color=(0,0,0))
        if self.transform:
            image = self.transform(image)
        label = self.label_map.get(label_name, 0)
        return image, label

# ---------------- TRANSFORMS ----------------
val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ---------------- METRICS ----------------
def compute_metrics(labels, preds, probs):
    cm = confusion_matrix(labels, preds, labels=[0,1])
    TN, FP, FN, TP = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)
    accuracy = accuracy_score(labels,preds)
    sensitivity = TP/(TP+FN) if (TP+FN)>0 else 0
    specificity = TN/(TN+FP) if (TN+FP)>0 else 0
    f1 = f1_score(labels,preds) if len(set(labels))>1 else 0
    try:
        auc = roc_auc_score(labels,probs) if len(set(labels))>1 else 0
    except ValueError:
        auc = 0
    return accuracy, sensitivity, specificity, f1, auc

# ---------------- LOAD MODEL ----------------
def load_model(path=MODEL_PATH):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
    model = model.to(DEVICE)
    checkpoint = torch.load(path,map_location=DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"✅ Model loaded from: {path}")
    return model

# ---------------- UNNORMALIZE ----------------
def unnormalize(img_tensor):
    img = img_tensor.permute(1,2,0).cpu().numpy()
    img = img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406])
    img = np.clip(img,0,1)
    return img

# ---------------- GRAD-CAM ----------------
def gradcam_single(model, image_tensor, pred_class):
    model.eval()
    image_input = image_tensor.unsqueeze(0).to(DEVICE)
    image_input.requires_grad = True
    activation, gradient = {}, {}

    def forward_hook(module, inp, out):
        activation['value'] = out

    def backward_hook(module, grad_in, grad_out):
        gradient['value'] = grad_out[0]

    h1 = model.features[-1].register_forward_hook(forward_hook)
    h2 = model.features[-1].register_full_backward_hook(backward_hook)
    output = model(image_input)
    loss = output[0,pred_class]
    model.zero_grad()
    loss.backward()

    act = activation['value'].squeeze(0).detach()
    grad = gradient['value'].squeeze(0).detach()
    pooled_grad = torch.mean(grad, dim=(1,2))
    for j in range(len(pooled_grad)):
        act[j] *= pooled_grad[j]
    heatmap = torch.mean(act,dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap,0)
    heatmap /= np.max(heatmap)+1e-8

    img = unnormalize(image_tensor)
    heatmap = cv2.resize(heatmap,(IMG_SIZE,IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
    superimposed = np.uint8(255*img)
    superimposed = cv2.addWeighted(superimposed,0.6,heatmap,0.4,0)/255.0
    h1.remove(); h2.remove()
    return superimposed

# ---------------- EVALUATE & SAVE MISCLASSIFIED ----------------
def evaluate_model(model, dataset_name, df, save_pdf=True):
    subset = df[df['dataset_name']==dataset_name] if 'dataset_name' in df.columns else df
    test_dataset = GlaucomaDataset(subset, split='test', transform=val_test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_labels, all_preds, all_probs = [],[],[]
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Evaluating {dataset_name}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = outputs.max(1)
            probs = torch.softmax(outputs, dim=1)[:,1]
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    acc,sens,spec,f1,auc = compute_metrics(all_labels, all_preds, all_probs)
    print(f"\n📊 Dataset: {dataset_name}")
    print(f"Accuracy: {acc*100:.2f}% | Sensitivity: {sens*100:.2f}% | Specificity: {spec*100:.2f}% | F1: {f1:.4f} | AUC: {auc:.4f}")

    misclassified_indices = [i for i,(t,p) in enumerate(zip(all_labels,all_preds)) if t!=p]

    # Save CSV of misclassified
    mis_list = []
    subset = subset.reset_index(drop=True)
    for idx in misclassified_indices:
        mis_list.append({
            'image_path': subset.iloc[idx]['image_path'],
            'true_label': 'Glaucoma' if all_labels[idx]==1 else 'Normal',
            'pred_label': 'Glaucoma' if all_preds[idx]==1 else 'Normal'
        })
    os.makedirs('misclassified_reports',exist_ok=True)
    mis_csv = os.path.join('misclassified_reports',f'{dataset_name}_misclassified.csv')
    pd.DataFrame(mis_list).to_csv(mis_csv,index=False)
    print(f"✅ Misclassified CSV saved: {mis_csv}")

    # Save PDF report with Grad-CAM for misclassified
    if save_pdf and len(mis_list)>0:
        pdf_path = os.path.join('misclassified_reports',f'{dataset_name}_misclassified.pdf')
        with PdfPages(pdf_path) as pdf:
            # First page summary
            fig, ax = plt.subplots(figsize=(8,6))
            ax.axis('off')
            summary_text = (
                f"Dataset: {dataset_name}\n"
                f"Accuracy: {acc*100:.2f}%\n"
                f"Sensitivity: {sens*100:.2f}%\n"
                f"Specificity: {spec*100:.2f}%\n"
                f"F1 Score: {f1:.4f}\n"
                f"AUC: {auc:.4f}\n"
                f"Total Misclassified Images: {len(mis_list)}"
            )
            ax.text(0.5,0.5,summary_text,fontsize=14,ha='center',va='center')
            pdf.savefig(); plt.close()

            # Grad-CAM for misclassified images
            n_per_page = 16
            for i in range(0,len(mis_list),n_per_page):
                plt.figure(figsize=(12,12))
                for j, item in enumerate(mis_list[i:i+n_per_page]):
                    img_path = item['image_path']
                    true_label = item['true_label']
                    pred_label = item['pred_label']
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img_t = val_test_transform(img)
                        cam = gradcam_single(model,img_t,0 if pred_label=='Normal' else 1)
                    except:
                        cam = np.zeros((IMG_SIZE,IMG_SIZE,3))
                    plt.subplot(4,4,j+1)
                    plt.imshow(cam)
                    plt.title(f"True:{true_label}\nPred:{pred_label}",fontsize=8)
                    plt.axis('off')
                plt.tight_layout()
                pdf.savefig(); plt.close()
        print(f"✅ PDF report saved: {pdf_path}")

    return mis_list, acc

# ---------------- MARK FOR RETRAINING ----------------
def mark_misclassified(df, mis_list):
    df['to_retrain'] = False
    for item in mis_list:
        # Only mark train images for oversampling
        if df.loc[df['image_path']==item['image_path'],'split'].values[0]=='train':
            df.loc[df['image_path']==item['image_path'],'to_retrain']=True
    return df

# ---------------- SAFE TRAINING (FINE-TUNE PREVIOUS MODEL) ----------------
def train_model_safe(df, prev_model):
    """Fine-tune previous model, oversample misclassified train images"""
    mis_df = df[(df['to_retrain']==True) & (df['split']=='train')]
    base_train_df = df[df['split']=='train']
    if len(mis_df)>0:
        df_aug = pd.concat([base_train_df, mis_df])
    else:
        df_aug = base_train_df

    train_dataset = GlaucomaDataset(df_aug, split='train', transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = prev_model
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1} Loss: {running_loss/len(train_loader):.4f}")

    save_path = os.path.join('models','glaucoma_mobilenet_retrained_iter.pth')
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"✅ Retrained model saved: {save_path}")
    return model

# ---------------- ITERATIVE RETRAINING ----------------
if __name__=="__main__":
    df = pd.read_csv(CSV_PATH)
    print(f"✅ Total images in CSV: {len(df)}")
    datasets = df['dataset_name'].unique() if 'dataset_name' in df.columns else ['Combined']

    iteration = 0
    model = load_model()

    while iteration<MAX_ITER:
        iteration +=1
        print(f"\n🔁 ITERATION {iteration} -----------------------------")

        total_misclassified = 0
        for dataset_name in datasets:
            mis_list, acc = evaluate_model(model, dataset_name, df, save_pdf=True)
            total_misclassified += len(mis_list)
            df = mark_misclassified(df, mis_list)

        print(f"\nIteration {iteration} complete. Total misclassified: {total_misclassified}")
        if total_misclassified==0:
            print("🎉 No misclassifications remaining. Stopping retraining.")
            break

        # Fine-tune model with previous weights
        model = train_model_safe(df, prev_model=model)

    corrected_csv = "labels_all_datasets_corrected_final.csv"
    df.to_csv(corrected_csv,index=False)
    print(f"✅ Final dataset CSV saved: {corrected_csv}")
