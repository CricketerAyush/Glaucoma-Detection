import torch
from torch.utils.data import DataLoader
from models import build_resnet
from data_loader import GlaucomaDataset

def train_model():
    model = build_resnet(num_classes=2)
    # TODO: add dataloaders, loss, optimizer, and training loop
    print("Training pipeline setup complete.")

if __name__ == "__main__":
    train_model()
