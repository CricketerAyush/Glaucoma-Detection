# src/train_model.py
import matplotlib.pyplot as plt
from data_loader import get_dataloaders

def visualize_batch(loader, n=6):
    """Visualize a batch of images from the DataLoader"""
    images, labels = next(iter(loader))
    plt.figure(figsize=(12, 4))
    for i in range(min(n, len(images))):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = (img * 0.5) + 0.5  # unnormalize if normalized
        plt.subplot(1, n, i+1)
        plt.imshow(img)
        plt.title(f"Label: {labels[i].item()}")
        plt.axis('off')
    plt.show()


def main():
    print("🔹 Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"✅ Data loaded successfully!")
    print(f"Train images: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # Visualize a few samples
    visualize_batch(train_loader)


if __name__ == "__main__":
    main()
