# preprocessing.py
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(img_size=128):
    """
    Returns Albumentations training transformations.
    Includes resizing, flips, brightness/contrast, rotation, and normalization.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
        A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
        ToTensorV2()
    ])

def get_val_transforms(img_size=128):
    """
    Returns Albumentations validation/test transformations.
    Only resize and normalize.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
        ToTensorV2()
    ])
