##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/setup/compare_splits.py
# Description:  Leak check: remove image pairs that may overlap across sets.
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Compare train, val and test, and remove anything that might be in two sets.

If a pair of images from different sets is suspicious, BOTH are removed from the sets.
The raw data is never touched. Removals are listed in removed.csv next to the sets.

    python scripts/setup/compare_splits.py          compare and remove (EuroSAT, the default)
    python scripts/setup/compare_splits.py --check  compare only, exit code 1 if anything is found
    python scripts/setup/compare_splits.py --folder data/fine_tuning/data_sets  (for the Mars sets)

Needs the GPU and takes several minutes. Run it again after every split run (eurosat/split.py or mars/split.py).

An image pair is suspicious if either test fires:
  1. Shift test: their fine detail matches at some shift. Small overlaps match by
     chance more easily, so they need a higher score.
  2. Pixel test: their pixels are nearly identical. This covers flat images like
     open water, which have no detail for the shift test to use.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

DATA_SETS = Path(__file__).resolve().parents[2] / "data" / "pretraining" / "data_sets"
NAMES = ("train", "val", "test")
COMPARE = (("val", "train"), ("test", "train"), ("val", "test"))

# Lower the scores or raise the pixel difference to remove more.
SHIFT_CUTOFFS = (  # (minimum shared pixels, score that counts as unsure)
    (1024, 0.70),  # at least 1/4 of the image
    (512, 0.85),  # at least 1/8
    (256, 0.92),  # at least 1/16
)
NO_DATA = 2  # this dark or darker is empty space (Mars photo edges), not ground
PIXEL_CUTOFF = 1.5  # root-mean-square difference, on the 0-255 scale

SIZE = 64
PAD = 2 * SIZE  # padding lets the FFT test every shift without wrapping around


def cutoff_per_shift():
    """For every (y, x) shift, the score a pair needs to count as unsure."""
    shift = torch.arange(PAD, device="cuda")
    side = (SIZE - torch.minimum(shift, PAD - shift)).clamp_min(0)
    height, width = side[:, None], side[None, :]
    area = height * width

    cutoff = torch.full((PAD, PAD), float("inf"), device="cuda")
    for min_area, score in reversed(SHIFT_CUTOFFS):
        cutoff[(area >= min_area) & (height >= 8) & (width >= 8)] = score
    return cutoff


def fine_detail(images):
    """Return each image's detail spectrum and its normalizer at every shift."""
    window = torch.fft.rfft2(torch.ones(SIZE, SIZE, device="cuda"), s=(PAD, PAD))
    spectra, scales = [], []
    for batch in images.split(500):
        gray = batch.cuda().float().mean(1, keepdim=True)
        detail = (gray - F.avg_pool2d(gray, 5, 1, 2, count_include_pad=False))[:, 0]
        empty = F.max_pool2d((gray <= NO_DATA).float(), 7, 1, 3)[:, 0]  # plus the edge it creates
        detail = detail * (1 - empty)
        energy = torch.fft.irfft2(
            torch.fft.rfft2(detail * detail, s=(PAD, PAD)) * window.conj(), s=(PAD, PAD)
        )
        spectra.append(torch.fft.rfft2(detail, s=(PAD, PAD)))
        scales.append(energy.clamp_min(1).rsqrt().half())
    return torch.cat(spectra), torch.cat(scales)


def shift_matches(first, second, cutoff):
    """Yield (i, j, score) for pairs whose detail matches at any shift."""
    opposite = -torch.arange(PAD, device="cuda") % PAD
    (first_spec, first_scale), (second_spec, second_scale) = first, second

    for start in range(0, len(second_spec), 2700):
        spec = second_spec[start:start + 2700].conj()
        scale = second_scale[start:start + 2700][:, opposite][:, :, opposite]
        for i in range(len(first_spec)):
            match = torch.fft.irfft2(first_spec[i] * spec, s=(PAD, PAD))
            ratio, where = (match * first_scale[i] * scale / cutoff).flatten(1).max(1)
            for j in (ratio > 1).nonzero().flatten().tolist():
                yield i, start + j, (ratio[j] * cutoff.flatten()[where[j]]).item()


def pixel_matches(first, second):
    """Yield (i, j, difference) for pairs with nearly identical pixels."""
    a, b = (images.cuda().float().flatten(1) for images in (first, second))
    for start in range(0, len(a), 300):
        distance = torch.cdist(a[start:start + 300], b, compute_mode="use_mm_for_euclid_dist")
        rms = distance / a.shape[1] ** 0.5
        for i, j in (rms < PIXEL_CUTOFF).nonzero().tolist():
            yield start + i, j, rms[i, j].item()


def find_unsure(sets):
    """Return {(set, index): why it is unsure}."""
    cutoff = cutoff_per_shift()
    details = {name: fine_detail(sets[name]["images"]) for name in NAMES}
    unsure = {}

    def record(a, b, matches, reason):
        for i, j, value in matches:
            pairs.add((i, j))
            unsure.setdefault((a, i), (reason, value, b, j))
            unsure.setdefault((b, j), (reason, value, a, i))

    for a, b in COMPARE:
        pairs = set()
        record(a, b, shift_matches(details[a], details[b], cutoff), "shift")
        record(a, b, pixel_matches(sets[a]["images"], sets[b]["images"]), "pixel")
        print(f"{a} vs {b}: {len(pairs)} unsure pairs", flush=True)

    return unsure


def print_summary(sets, unsure):
    removed = {name: {i for n, i in unsure if n == name} for name in NAMES}
    print(f"\n{'label':24}" + "".join(f"{name + ' out':>11}{name + ' left':>12}" for name in NAMES))
    for label, class_name in enumerate(sets["train"]["classes"]):
        row = f"{class_name:24}"
        for name in NAMES:
            labels = sets[name]["labels"].tolist()
            out = sum(labels[i] == label for i in removed[name])
            row += f"{out:11}{labels.count(label) - out:12}"
        print(row)

    row = f"{'TOTAL':24}"
    for name in NAMES:
        row += f"{len(removed[name]):11}{len(sets[name]['files']) - len(removed[name]):12}"
    print(row)
    total = sum(len(sets[name]["files"]) for name in NAMES)
    print(f"\n{len(unsure)} of {total} images are unsure ({100 * len(unsure) / total:.2f}%)")


def remove_unsure(sets, unsure, folder):
    # Build the log first, while the indices still point at the original rows.
    rows = []
    for (name, i), (reason, value, other, j) in sorted(unsure.items()):
        rows.append([sets[name]["files"][i], name, reason, f"{value:.3f}", sets[other]["files"][j], other])

    for name in NAMES:
        data = sets[name]
        keep = [i for i in range(len(data["files"])) if (name, i) not in unsure]
        cleaned = {
            "images": data["images"][keep],
            "labels": data["labels"][keep],
            "classes": data["classes"],
            "files": [data["files"][i] for i in keep],
        }
        torch.save(cleaned, folder / f"{name}.pt")

    with open(folder / "removed.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "removed_from", "test", "value", "matched_file", "matched_set"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare the splits and remove anything unsure.")
    parser.add_argument("--check", action="store_true", help="report only, change nothing")
    parser.add_argument("--folder", type=Path, default=DATA_SETS, help="which sets to compare")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("This comparison needs the GPU. Is the .venv active?")

    sets = {name: torch.load(args.folder / f"{name}.pt", weights_only=True) for name in NAMES}
    unsure = find_unsure(sets)
    print_summary(sets, unsure)

    if args.check:
        sys.exit(1 if unsure else 0)
    if unsure:
        remove_unsure(sets, unsure, args.folder)
        print(f"Removed from the sets and logged in {args.folder / 'removed.csv'}")


if __name__ == "__main__":
    main()
