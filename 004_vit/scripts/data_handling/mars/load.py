##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/data_handling/mars/load.py
# Description:  Download the Mars-Bench landmark images and read labels.
##############################################################################

"""Download and read the raw Mars images and labels for fine-tuning (see docs/citation.md)."""

import csv
from pathlib import Path

from torchvision.datasets.utils import download_and_extract_archive, download_url

URL = "https://zenodo.org/records/15494633/files"
NUM_IMAGES = 10_815
MD5 = {  # published on the Zenodo record
    "data.zip": "92264261812ef785c456c21797fe4690",
    "annotation.csv": "80a0a76c8bcd4dd2f96720683f88ae0c",
    "mapping.json": "5b9af123c5369f54f2d2e5c593c1df3b",
}

# parents[3] is the project root, so this works from any working directory.
RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "fine_tuning" / "raw"

if __name__ == "__main__":
    for name in ("annotation.csv", "mapping.json"):  # the labels and the class names
        download_url(f"{URL}/{name}", RAW_DIR, filename=name, md5=MD5[name])

    if len(list(RAW_DIR.glob("*/*/*.jpg"))) != NUM_IMAGES:
        download_and_extract_archive(
            f"{URL}/data.zip", RAW_DIR, filename="data.zip", md5=MD5["data.zip"], remove_finished=True
        )

    with open(RAW_DIR / "annotation.csv", newline="") as file:
        labels = sorted({row["feature_name"] for row in csv.DictReader(file)})
    print(f"{len(list(RAW_DIR.glob('*/*/*.jpg')))} images, {len(labels)} labels: {labels}")
