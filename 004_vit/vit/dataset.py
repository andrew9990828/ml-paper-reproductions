##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         vit/dataset.py
# Description:  Data pipeline: loaders, normalization, augmentation.
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Data pipeline for the ViT. It's the same idea as for a CNN.

    saved .pt split -> augment (train only) -> normalize -> batches of [B, 3, 64, 64]

Check it with: python vit/dataset.py
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomCrop

# Grow the image by 4 px per side (mirrored), then take a random 64x64 crop of it.
shift = RandomCrop(64, padding=4, padding_mode="reflect")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FOLDERS = {
    "eurosat": DATA_DIR / "pretraining" / "data_sets",  # pretraining
    "mars": DATA_DIR / "fine_tuning" / "data_sets",  # fine-tuning
}


def load_split(name, split):
    return torch.load(FOLDERS[name] / f"{split}.pt", weights_only=True)


def channel_stats(images):
    """Mean and std per channel on a 0-1 scale. Only ever call this on train."""
    total = torch.zeros(3, dtype=torch.float64)
    total_squared = torch.zeros(3, dtype=torch.float64)

    for batch in images.split(1000):  # in chunks, so RAM stays low
        batch = batch.double() / 255
        total += batch.sum(dim=(0, 2, 3))
        total_squared += (batch**2).sum(dim=(0, 2, 3))

    num_pixels = len(images) * images.shape[2] * images.shape[3]
    mean = total / num_pixels
    std = (total_squared / num_pixels - mean**2).sqrt()
    return mean.float(), std.float()


def augment(image):
    """One of the 8 flips and rotations, then a random shift of up to 4 px.

    Flips and rotations are fine because there's no 'up' when seen from orbit. The shift
    slides the pixels by up to 4 px in x and y (the gap is filled by mirroring), so
    patches don't always cut the scene at the same places. The shape and label don't change.
    There is no color jitter, because Forest and SeaLake differ mostly by subtle color.
    """
    image = torch.rot90(image, k=int(torch.randint(4, ())), dims=(1, 2))
    if torch.rand(()) < 0.5:
        image = image.flip(2)
    image = shift(image)
    return image


class SplitDataset(Dataset):
    def __init__(self, data, mean, std, train=False):
        self.images = data["images"]  # uint8 [N, 3, 64, 64]
        self.labels = data["labels"]  # int64 [N]
        self.classes = data["classes"]
        self.mean = mean.view(3, 1, 1)
        self.std = std.view(3, 1, 1)
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        if self.train:
            image = augment(image)
        image = (image.float() / 255 - self.mean) / self.std
        return image, self.labels[index]


def get_loaders(name="eurosat", batch_size=256):
    """Return the train and val loaders."""
    train_data = load_split(name, "train")
    mean, std = channel_stats(train_data["images"])

    train_set = SplitDataset(train_data, mean, std, train=True)
    val_set = SplitDataset(load_split(name, "val"), mean, std)  # train's stats, no augmentation

    # The data is already in RAM, so extra workers would only copy it.
    train_loader = DataLoader(train_set, batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size, pin_memory=True)
    return train_loader, val_loader


def get_test_loader(name="eurosat", batch_size=256):
    """For the final evaluation only."""
    mean, std = channel_stats(load_split(name, "train")["images"])
    return DataLoader(SplitDataset(load_split(name, "test"), mean, std), batch_size, pin_memory=True)


if __name__ == "__main__":
    for name in FOLDERS:
        train_loader, val_loader = get_loaders(name)
        images, labels = next(iter(train_loader))
        data = train_loader.dataset

        print(name)
        print(f"  train {len(data):,}, val {len(val_loader.dataset):,}, classes {len(data.classes)}")
        print(f"  train mean {[round(v, 3) for v in data.mean.flatten().tolist()]}")
        print(f"  train std  {[round(v, 3) for v in data.std.flatten().tolist()]}")
        print(f"  batch {list(images.shape)} {images.dtype}, labels {list(labels.shape)} {labels.dtype}")
        print(f"  normalized batch mean {images.mean():.2f}, std {images.std():.2f} (should be near 0 and 1)")
