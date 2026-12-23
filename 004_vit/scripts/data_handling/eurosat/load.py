##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/data_handling/eurosat/load.py
# Description:  Download the EuroSAT RGB images and read their labels.
##############################################################################

"""Download and read the raw EuroSAT RGB images and labels (see docs/citation_pretrain.md)."""

from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.datasets.utils import download_and_extract_archive

URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"  # published on the Zenodo record
NUM_IMAGES = 27_000

# parents[3] is the project root, so this works from any working directory.
RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "pretraining" / "raw"
DATASET_DIR = RAW_DIR / "EuroSAT_RGB"

if __name__ == "__main__":
    if len(list(DATASET_DIR.glob("*/*.jpg"))) != NUM_IMAGES:
        # remove_finished deletes the zip once it has been extracted.
        download_and_extract_archive(
            URL, RAW_DIR, filename="EuroSAT_RGB.zip", md5=MD5, remove_finished=True
        )

    # Each folder name is the label for the images inside it.
    dataset = ImageFolder(DATASET_DIR)
    print(f"{len(dataset)} images, {len(dataset.classes)} labels: {dataset.classes}")
