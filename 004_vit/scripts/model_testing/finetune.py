##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/model_testing/finetune.py
# Description:  Train the ViT on Mars: fine-tune the backbone or from scratch.
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Train the ViT on Mars: fine-tuned from the EuroSAT backbone, or from scratch as the control.

    python scripts/model_testing/finetune.py --mode finetune --run-name mars_ft_1
    python scripts/model_testing/finetune.py --mode scratch  --run-name mars_scratch_1

finetune: load the EuroSAT weights without the head, then
    stage 1 (head only): the backbone is frozen and in eval mode, only the new 8-class head learns
    stage 2 (full):      everything is unfrozen, at a low learning rate
scratch:  random weights, everything trains from the start, as the EuroSAT run did.

Same model in both (dropout 0.1, 8 classes). Mars is 81% "Other", so the loss is weighted by class and the
best epoch is picked on val macro-F1, not accuracy. The Mars TEST set is never touched here.
Outputs: data/weights/<run-name>_best.pt, plots/<run-name>.png and .json. It refuses to overwrite them.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the plot, don't open a window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

project_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_dir))

from vit.dataset import get_loaders
from vit.model import ViT

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["finetune", "scratch"], required=True)
parser.add_argument("--run-name", required=True)
parser.add_argument("--backbone", type=Path, default=project_dir / "data" / "weights" / "eurosat_run3_shift_best.pt")
parser.add_argument("--head-epochs", type=int, default=10)
parser.add_argument("--full-epochs", type=int, default=30, help="the only stage when --mode scratch, use 100 there")
parser.add_argument("--head-lr", type=float, default=1e-3, help="the new head is random, so it can take a bigger LR")
parser.add_argument("--full-lr", type=float, default=5e-5, help="low for finetune. Use 3e-4 for scratch")
parser.add_argument("--out-dir", type=Path, default=project_dir, help="where data/weights and plots go (for tests)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

weights_file = args.out_dir / "data" / "weights" / f"{args.run_name}_best.pt"
plot_file = args.out_dir / "plots" / f"{args.run_name}.png"
history_file = plot_file.with_suffix(".json")
for path in (weights_file, plot_file, history_file):
    if path.exists():
        sys.exit(f"{path} already exists. Pick a new --run-name, so nothing is overwritten.")
weights_file.parent.mkdir(parents=True, exist_ok=True)
plot_file.parent.mkdir(parents=True, exist_ok=True)

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

train_loader, val_loader = get_loaders("mars")
classes = train_loader.dataset.classes
num_classes = len(classes)

# Weight each class by N / (K * count), so every class counts equally in the loss in total.
counts = torch.bincount(train_loader.dataset.labels, minlength=num_classes).float()
class_weights = (counts.sum() / (num_classes * counts)).to(device)
weighted_loss = nn.CrossEntropyLoss(weight=class_weights)
plain_loss = nn.CrossEntropyLoss(reduction="sum")  # for val: comparable across runs

model = ViT(num_classes=num_classes, dropout=0.1).to(device)

if args.mode == "finetune":
    state = torch.load(args.backbone, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("head.")}  # the head's size is different
    result = model.load_state_dict(state, strict=False)
    assert set(result.missing_keys) == {"head.weight", "head.bias"} and not result.unexpected_keys, result
    print(f"Loaded {args.backbone.name}. Only the head is new: {result.missing_keys}")


def evaluate():
    """Val loss (per image), accuracy, macro-F1 and per-class recall. No augmentation, no gradients."""
    model.eval()
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total_loss = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            logits = model(x.to(device))
            total_loss += plain_loss(logits, y.to(device)).item()
            confusion += torch.bincount(y * num_classes + logits.argmax(1).cpu(), minlength=num_classes**2).view(
                num_classes, num_classes
            )
    return metrics_from(confusion, total_loss / confusion.sum().item())


def metrics_from(confusion, loss):
    true_pos = confusion.diag().float()
    per_true = confusion.sum(1).float()  # how many images of each class
    per_pred = confusion.sum(0).float()  # how many predicted as each class
    recall = true_pos / per_true.clamp(min=1)
    f1 = 2 * true_pos / (per_true + per_pred).clamp(min=1)
    return {
        "loss": loss,
        "acc": (true_pos.sum() / confusion.sum()).item(),
        "macro_f1": f1.mean().item(),
        "recall": recall.tolist(),
    }


# What always guessing the biggest class scores, for reference.
majority = int(counts.argmax())
all_majority = torch.zeros(num_classes, num_classes, dtype=torch.long)
val_labels = val_loader.dataset.labels
for c in range(num_classes):
    all_majority[c, majority] = int((val_labels == c).sum())
baseline = metrics_from(all_majority, 0.0)
print(f"Classes: {classes}")
print(f"Train counts: {counts.long().tolist()}, class weights: {[round(w, 2) for w in class_weights.tolist()]}")
print(f"Always guessing '{classes[majority]}': val acc {baseline['acc']:.2%}, macro-F1 {baseline['macro_f1']:.3f}\n")

history = []  # one dict per epoch
best = {"macro_f1": -1.0}
epoch_count = 0


def run_stage(name, epochs, lr, freeze_backbone):
    global best, epoch_count
    for p in model.parameters():
        p.requires_grad = True
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    print(f"--- {name}: {epochs} epochs, lr {lr}, {sum(p.numel() for p in params):,} trainable parameters")

    for _ in range(epochs):
        # requires_grad=False doesn't switch dropout off, so a frozen backbone also has to be in eval mode.
        model.train(not freeze_backbone)
        total, batches = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = weighted_loss(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1

        epoch_count += 1
        val = evaluate()
        val.update(epoch=epoch_count, stage=name, train_loss=total / batches)
        history.append(val)
        if val["macro_f1"] > best["macro_f1"]:
            best = val
            torch.save(model.state_dict(), weights_file)
        print(
            f"epoch {epoch_count:3d} [{name}] train {val['train_loss']:.4f}  val loss {val['loss']:.4f}  "
            f"acc {val['acc']:.2%}  macro-F1 {val['macro_f1']:.3f}  (best {best['macro_f1']:.3f} @ {best['epoch']})"
        )


if args.mode == "finetune":
    run_stage("head", args.head_epochs, args.head_lr, freeze_backbone=True)
    run_stage("full", args.full_epochs, args.full_lr, freeze_backbone=False)
else:
    run_stage("full", args.full_epochs, args.full_lr, freeze_backbone=False)

# Plot and save the numbers, so the writeup can redraw them later.
epochs = [h["epoch"] for h in history]
fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(16, 6))
ax_loss.plot(epochs, [h["train_loss"] for h in history], label="train (weighted)")
ax_loss.plot(epochs, [h["loss"] for h in history], marker="o", label="val (plain)")
ax_loss.set(xlabel="epoch", ylabel="loss", title=f"{args.run_name}: loss")
ax_f1.plot(epochs, [h["macro_f1"] for h in history], marker="o", color="tab:green", label="val macro-F1")
ax_f1.axhline(baseline["macro_f1"], color="gray", linestyle="--", label=f"always '{classes[majority]}'")
ax_f1.set(xlabel="epoch", ylabel="macro-F1", title=f"{args.run_name}: val macro-F1 (best {best['macro_f1']:.3f})")
for ax in (ax_loss, ax_f1):
    stage_change = [h["epoch"] for i, h in enumerate(history) if i and h["stage"] != history[i - 1]["stage"]]
    for e in stage_change:
        ax.axvline(e - 0.5, color="tab:red", linestyle=":", label="unfrozen" if ax is ax_loss else None)
    ax.legend()
    ax.grid(alpha=0.3)
fig.savefig(plot_file)
history_file.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "classes": classes,
                                    "baseline": baseline, "best": best, "history": history}, indent=1))

print(f"\nBest epoch {best['epoch']} ({best['stage']}): macro-F1 {best['macro_f1']:.3f}, acc {best['acc']:.2%}, "
      f"val loss {best['loss']:.4f}")
for name, r in zip(classes, best["recall"]):
    print(f"  {name:22s} recall {r:.1%}")
print(f"Saved {weights_file.name}, {plot_file.name}, {history_file.name}")
