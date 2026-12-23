##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/data_handling/mars/split.py
# Description:  Split Mars by photo site, close to 80/10/10 per label.
##############################################################################

"""Split and process the Mars data as close to 80/10/10 per label as leakage allows.

Crops from one photo, and photos of the same ground (site_groups.txt), form a site.
A site always stays in one set. Because sites can't be cut, the script searches random
assignments of sites for the one closest to 80/10/10 for every label.

The published split isn't used, because it puts photos of the same ground in different sets.
Run mars/load.py first.
Run `python scripts/setup/compare_splits.py --folder data/fine_tuning/data_sets` after.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

SEED = 42  # same seed = same split
NAMES = ("train", "val", "test")
SHARES = np.array([0.8, 0.1, 0.1])
RESTARTS = 100  # random starting assignments to try
STEPS = 8_000  # single-site moves to try from each start
IMAGE_SIZE = 64  # what the pretrained ViT expects

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "fine_tuning"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "data_sets"
SITE_FILE = Path(__file__).with_name("site_groups.txt")


def read_images():
    """Return the file, label number and source photo of every image, plus the class names."""
    with open(RAW_DIR / "annotation.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    mapping = json.loads((RAW_DIR / "mapping.json").read_text())

    # The raw folders follow the published split, so it is part of each path.
    files = [f"{row['split']}/{row['feature_name']}/{row['file_id']}" for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    photos = [row["file_id"].rsplit("_RED-", 1)[0] for row in rows]
    classes = [mapping[str(i)][1] for i in range(len(mapping))]
    return files, labels, photos, classes


def find_sites(photos):
    """Return a site number for every image."""
    site_name = {photo: photo for photo in photos}
    for line in SITE_FILE.read_text().splitlines():
        if not line.startswith("#"):
            group = line.split()
            site_name.update({photo: group[0] for photo in group})

    number = {name: i for i, name in enumerate(sorted(set(site_name.values())))}
    return np.array([number[site_name[photo]] for photo in photos])


def assign_sites(labels, sites):
    """Return the set number (0 train, 1 val, 2 test) for every site."""
    rng = np.random.default_rng(SEED)
    num_labels = labels.max() + 1

    # One row per site: its images of each label, then its total.
    content = np.zeros((sites.max() + 1, num_labels + 1))
    np.add.at(content, (sites, labels), 1)
    content[:, -1] = content.sum(1)

    totals = content.sum(0)
    target = SHARES[:, None] * totals
    weight = np.ones(num_labels + 1)
    weight[-1] = 10  # the overall split matters most

    def error(counts):
        return (((counts - target) / totals) ** 2 * weight).sum()

    best, best_error = None, np.inf
    for _ in range(RESTARTS):
        owner = rng.choice(3, size=len(content), p=SHARES)
        counts = np.stack([content[owner == s].sum(0) for s in range(3)])
        current = error(counts)

        for site, new in zip(rng.integers(len(content), size=STEPS), rng.integers(3, size=STEPS)):
            old = owner[site]
            if old == new:
                continue
            moved = counts.copy()
            moved[old] -= content[site]
            moved[new] += content[site]
            moved_error = error(moved)
            if moved_error <= current:  # keep the move if it's no worse
                owner[site], counts, current = new, moved, moved_error

        if current < best_error:
            best, best_error = owner.copy(), current
    return best


def process(file):
    """Resize to 64x64 and repeat the gray channel 3 times, to match the pretrained ViT."""
    with Image.open(RAW_DIR / file) as image:
        small = image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return pil_to_tensor(small).repeat(3, 1, 1)


def main():
    files, labels, photos, classes = read_images()
    sites = find_sites(photos)
    image_set = assign_sites(labels, sites)[sites]

    for site in np.unique(sites):
        if len(set(image_set[sites == site])) != 1:
            raise RuntimeError("A site ended up in more than one set.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(NAMES):
        indices = np.where(image_set == number)[0]
        data = {
            "images": torch.stack([process(files[i]) for i in indices]),  # uint8 [N, 3, 64, 64]
            "labels": torch.tensor(labels[indices], dtype=torch.long),  # int64 [N]
            "classes": classes,  # label number -> name
            "files": [files[i] for i in indices],  # where each image came from
        }
        torch.save(data, OUT_DIR / f"{name}.pt")
        counts = data["labels"].bincount(minlength=len(classes)).tolist()
        print(f"{name:5} {len(indices):6} images, per label: {counts}")


if __name__ == "__main__":
    main()
    print("Now run scripts/setup/compare_splits.py --folder data/fine_tuning/data_sets")
