# =============================================================================
# Author: Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 12/21/26
# File: prep_data.py
#
# Splits our training & validation sets, and saves the official MNIST test set.
# The train/val split is unseeded, so it is only created if it doesn't exist yet.
# Re-splitting would mix old validation images into training.
# =============================================================================
import torch
from torch.utils.data import random_split

from pathlib import Path

from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

data_dir = Path(__file__).resolve().parents[1] / "data"
train_dir = data_dir / "data_sets" / "training"
val_dir = data_dir / "data_sets" / "validation"
test_dir = data_dir / "data_sets" / "test"

# Splits I chose.
train_split, validation_split = 0.9, 0.1

if (train_dir / "train.pt").exists() and (val_dir / "validation.pt").exists():
    print("train.pt and validation.pt already exist, leaving them alone.")
else:
    digits = MNIST(root=data_dir, train=True, download=True, transform=ToTensor())

    # Split the data.
    train_data, validation_data = random_split(digits, (train_split, validation_split))

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "images": digits.data[train_data.indices],
            "labels": digits.targets[train_data.indices],
        },
        train_dir / "train.pt",
    )

    torch.save(
        {
            "images": digits.data[validation_data.indices],
            "labels": digits.targets[validation_data.indices],
        },
        val_dir / "validation.pt",
    )

# The official 10,000 image MNIST test set. Never used for training or choosing checkpoints.
test_digits = MNIST(root=data_dir, train=False, download=True, transform=ToTensor())
test_dir.mkdir(parents=True, exist_ok=True)
torch.save(
    {"images": test_digits.data, "labels": test_digits.targets},
    test_dir / "test.pt",
)
print(f"test.pt saved: {len(test_digits)} images")
