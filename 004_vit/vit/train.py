##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         vit/train.py
# Description:  EuroSAT pretraining: train, validate, save best, plot.
##############################################################################

import sys
import torch
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
from dataset import SplitDataset
from model import ViT
from dataset import get_loaders


# Global Vars:
EPOCHS = 100
LOSS_FUNCTION = nn.CrossEntropyLoss()
GLOBAL_STEP = 0
RECORD_TRAIN_LOSS = 50
VALIDATE_EVERY = 500
RUN_NAME = "run4_lower_LR"  # change per run, so files from earlier runs aren't overwritten
ROOT = Path(__file__).resolve().parents[1]
PLOT_FILE = ROOT / "plots" / f"{RUN_NAME}.png"
CHECKPOINT_FILE = ROOT / "data" / "weights" / f"eurosat_{RUN_NAME}_best.pt"

# Refuse to start if this run name was used before. Windows ignores case in file names,
# so "run4_lower_LR" and "run4_lower_lr" are the same file, and exists() sees that too.
for path in (PLOT_FILE, CHECKPOINT_FILE):
    if path.exists():
        sys.exit(f"{path} already exists. Change RUN_NAME, so nothing is overwritten.")

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


train_loader, val_loader = get_loaders()

model = ViT(dropout=0.1).to(device)
optim = optim.AdamW(model.parameters(), lr=0.00015)
model.train()

def validate():
    model.eval()

    total_loss = 0
    batches = 0
    correct = 0
    seen = 0

    with torch.no_grad():
        for x, y in val_loader:
            inputs = x.to(device)
            targets = y.to(device)

            logits = model(inputs)

            loss = LOSS_FUNCTION(logits, targets)

            total_loss += loss.item()

            batches += 1

            correct += (logits.argmax(dim=1) == targets).sum().item()
            seen += len(targets)

    model.train()

    return total_loss/batches, correct/seen

fig, (ax, ax_acc) = plt.subplots(1, 2, figsize=(16, 6))

def update_plot():
    """Redraw the losses and the val accuracy, and overwrite the PNG."""
    ax.clear()
    ax.plot([step for step, _ in train_losses], [loss for _, loss in train_losses], alpha=0.7, label="train")
    ax.plot([step for step, _ in val_losses], [loss for _, loss in val_losses], marker="o", label="val")
    ax.set(xlabel="step", ylabel="loss", title=f"Loss, step {GLOBAL_STEP:,}")
    ax.legend()
    ax.grid(alpha=0.3)

    ax_acc.clear()
    ax_acc.plot([step for step, _ in val_accs], [acc * 100 for _, acc in val_accs], marker="o", color="tab:green")
    ax_acc.set(xlabel="step", ylabel="val accuracy (%)", title="Val accuracy (run 2 was 94.92%)")
    ax_acc.axhline(94.92, color="gray", linestyle="--", label="run 2")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)
    try:
        fig.savefig(PLOT_FILE)
    except OSError as error:  # a locked image shouldn't stop training
        print(f"Couldn't update the plot: {error}")

train_losses = []
val_losses = []
val_accs = []
best = float("inf")
for _ in range(EPOCHS):
    for x, y in train_loader:
        inputs = x.to(device)
        targets = y.to(device)

        # Clear grads everytime
        optim.zero_grad()

        logits = model(inputs)

        loss = LOSS_FUNCTION(logits, targets)

        loss.backward()

        optim.step()

        GLOBAL_STEP += 1

        if GLOBAL_STEP % VALIDATE_EVERY == 0:
            val_loss, val_acc = validate()
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), CHECKPOINT_FILE)
            val_losses.append((GLOBAL_STEP, val_loss))
            val_accs.append((GLOBAL_STEP, val_acc))
            print(f"step {GLOBAL_STEP:,}: val loss {val_loss:.4f}, val acc {val_acc:.2%}, best loss {best:.4f}")

        if GLOBAL_STEP % RECORD_TRAIN_LOSS == 0:
            train_losses.append((GLOBAL_STEP, loss.item()))
            update_plot()

update_plot()
plt.show()  # zoom and pan, waits until the window is closed
