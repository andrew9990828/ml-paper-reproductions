##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/data_handling/eurosat/split.py
# Description:  Split EuroSAT 80/10/10 per label, keeping overlaps together.
##############################################################################

"""Randomly split the raw images 80/10/10 per label into data/pretraining/data_sets.

Nothing in val or test may be in train. Some EuroSAT images show the same ground
shifted a few pixels, so those are listed in overlap_groups.txt and each group
is kept together in one set. Run eurosat/load.py first, and scripts/setup/compare_splits.py after.
"""

from pathlib import Path

import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms.functional import pil_to_tensor

SEED = 42  # same seed = same split
VAL_PERCENT = 10
TEST_PERCENT = 10  # train gets everything that is left

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "pretraining"
RAW_DIR = DATA_DIR / "raw" / "EuroSAT_RGB"
OUT_DIR = DATA_DIR / "data_sets"
OVERLAP_FILE = Path(__file__).with_name("overlap_groups.txt")


def make_groups(files):
    """Return lists of image indices. Most images are a group of one."""
    index_of = {file: i for i, file in enumerate(files)}
    lines = OVERLAP_FILE.read_text().splitlines()
    groups = [[index_of[file] for file in line.split()] for line in lines if not line.startswith("#")]

    grouped = {i for group in groups for i in group}
    return groups + [[i] for i in range(len(files)) if i not in grouped]


def split_by_label(labels, groups):
    """Deal shuffled groups into val and test until each label's share is full."""
    generator = torch.Generator().manual_seed(SEED)
    per_label = labels.bincount()

    # How many more images of each label val and test can still take.
    room = {
        "val": per_label * VAL_PERCENT // 100,
        "test": per_label * TEST_PERCENT // 100,
    }
    splits = {"train": [], "val": [], "test": []}

    for g in torch.randperm(len(groups), generator=generator).tolist():
        group = groups[g]
        needed = labels[group].bincount(minlength=len(per_label))

        destination = "train"
        for name in ("val", "test"):
            if (needed <= room[name]).all():
                room[name] -= needed
                destination = name
                break

        splits[destination].extend(group)

    return splits


def check_no_leakage(splits, groups, total):
    """Stop before saving if an image or group is shared, or an image is missing."""
    train, val, test = (set(splits[name]) for name in ("train", "val", "test"))

    if train & val or train & test or val & test:
        raise RuntimeError("An image is in more than one set.")
    if len(train | val | test) != total:
        raise RuntimeError("An image was left out of the split.")
    for group in groups:
        if not any(set(group) <= part for part in (train, val, test)):
            raise RuntimeError("Overlapping images ended up in different sets.")


def main():
    dataset = ImageFolder(RAW_DIR, transform=pil_to_tensor)
    labels = torch.tensor(dataset.targets)
    files = [Path(path).relative_to(RAW_DIR).as_posix() for path, _ in dataset.samples]

    groups = make_groups(files)
    splits = split_by_label(labels, groups)
    check_no_leakage(splits, groups, total=len(dataset))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, indices in splits.items():
        data = {
            "images": torch.stack([dataset[i][0] for i in indices]),  # uint8 [N, 3, 64, 64]
            "labels": labels[indices],  # int64 [N]
            "classes": dataset.classes,  # label number -> name
            "files": [files[i] for i in indices],  # where each image came from
        }
        torch.save(data, OUT_DIR / f"{name}.pt")
        print(f"{name:5} {len(indices):6} images, per label: {data['labels'].bincount().tolist()}")


if __name__ == "__main__":
    main()
    print("Now run scripts/setup/compare_splits.py to remove anything unsure.")
