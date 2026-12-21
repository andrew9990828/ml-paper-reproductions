# =============================================================================
# Skeleton of: prep_data.py   (fill in every TODO, then delete its raise line)
#
# Splits MNIST into training, validation, and test files before the model
# ever sees it.
# =============================================================================
import torch
from torch.utils.data import random_split

from pathlib import Path

from torchvision.datasets import MNIST

SEED = 42
data_dir = Path(__file__).resolve().parents[1] / "data"
train_dir = data_dir / "data_sets" / "training"
val_dir = data_dir / "data_sets" / "validation"
test_dir = data_dir / "data_sets" / "test"

# Splits to use for the 60,000 training images.
train_split, validation_split = 0.9, 0.1

# TODO 1: Download MNIST with torchvision: MNIST(root=data_dir, train=True,
# download=True). Don't pass a transform; keep the raw uint8 pixels (0-255).
# Scaling to 0-1 happens later, in train.py.
# Then split it with random_split((train_split, validation_split)). Pass
# generator=torch.Generator().manual_seed(SEED). Seed it! If you ever re-split
# without a seed, old validation images can land in training and your
# validation scores quietly stop meaning anything.
# Bonus: skip this whole step if train.pt and validation.pt already exist.
raise NotImplementedError("TODO: download MNIST and split it")

# TODO 2: Make train_dir and val_dir, then torch.save one dictionary per split
# with EXACTLY these keys: "images" and "labels".
#   images: digits.data[split.indices]      labels: digits.targets[split.indices]
# Files: training/train.pt and validation/validation.pt.
raise NotImplementedError("TODO: save the train and validation files")

# TODO 3: The official test set is MNIST(root=data_dir, train=False, ...).
# Save its .data and .targets the same way to test_dir / "test.pt".
# It is never used for training or for choosing a checkpoint.
raise NotImplementedError("TODO: save the test file")

# TODO 4: Print the three sizes. Check: 54,000 / 6,000 / 10,000.
# No image should be in two splits.
