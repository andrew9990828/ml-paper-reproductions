##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         vit/evaluate.py
# Description:  Score saved weights: loss, perplexity, accuracy per split.
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Score saved weights: loss, perplexity and accuracy per split. No augmentation, no training.

    python vit/evaluate.py data/weights/eurosat_run3_shift_best.pt          # train and val
    python vit/evaluate.py data/weights/eurosat_run3_shift_best.pt --test   # adds test. Do this ONCE.

Perplexity here is exp(mean cross-entropy per image): the effective number of classes the model
is torn between. 1.0 is perfect, and the number of classes is random guessing.
"""

import argparse
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SplitDataset, channel_stats, get_test_loader, get_loaders, load_split
from model import ViT


def score(model, loader, device):
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device)).cpu()
            losses.append(F.cross_entropy(logits, y, reduction="none"))
            preds.append(logits.argmax(dim=1))
            targets.append(y)
    return torch.cat(losses), torch.cat(preds), torch.cat(targets)


def report(name, losses, preds, targets):
    loss = losses.mean().item()
    correct = int((preds == targets).sum())
    print(f"{name:6s} n={len(targets):6,}  loss {loss:.4f}  perplexity {math.exp(loss):.3f}  "
          f"acc {correct / len(targets):.2%} ({correct:,}/{len(targets):,})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--dataset", default="eurosat")
    parser.add_argument("--test", action="store_true", help="also score the test split (once, at the end)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = get_loaders(args.dataset)
    classes = train_loader.dataset.classes

    model = ViT(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(args.weights, weights_only=True))
    model.eval()

    # Train without augmentation, so it measures the model and not the shifts.
    train_data = load_split(args.dataset, "train")
    mean, std = channel_stats(train_data["images"])
    clean_train = DataLoader(SplitDataset(train_data, mean, std, train=False), 256)

    print(f"weights: {args.weights}  ({len(classes)} classes, random guessing = perplexity {len(classes)})")
    report("train", *score(model, clean_train, device))
    report("val", *score(model, val_loader, device))

    if args.test:
        losses, preds, targets = score(model, get_test_loader(args.dataset), device)
        report("test", losses, preds, targets)
        print("\nper-class recall on test:")
        for i, name in enumerate(classes):
            mask = targets == i
            print(f"  {name:22s} n={int(mask.sum()):4d}  {(preds[mask] == i).float().mean():.1%}")
