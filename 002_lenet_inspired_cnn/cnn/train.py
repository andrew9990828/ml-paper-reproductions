# =============================================================================
# Author: Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 12/21/26
# File: train.py
#
#
# Literally the same idea as any other training loop we've ever made
# 
# Mental Model:
#   1. Load data
#   2. Batch data
#   3. Pass through the CNN
#   4. Loss? Right prediction?
#   5. Backprop calc gradients
#   6. Feed those grads to an optimizer
#   7. Keep Training
#   8. Validate after every epoch, save the checkpoint with the lowest
#      validation loss, and redraw the loss/accuracy plot
# =============================================================================
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from model import CNN
from pathlib import Path
from torch.utils.data import TensorDataset

project_dir = Path(__file__).resolve().parent.parent
training_dir = project_dir / "data" / "data_sets" / "training" / "train.pt"
validation_dir = project_dir / "data" / "data_sets" / "validation" / "validation.pt"

# GLOBAL VARS
EPOCHS = 10
LOSS_FUNCTION = nn.CrossEntropyLoss()
RUN_NAME = "final_run"
CHECKPOINT_FILE = project_dir / "data" / "weights" / f"{RUN_NAME}.pt"
CHECKPOINT_FILE.parent.mkdir(exist_ok=True)
PLOT_FILE = project_dir / "plots" / f"{RUN_NAME}.png"
PLOT_FILE.parent.mkdir(exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

train_data = torch.load(training_dir)
val_data = torch.load(validation_dir)
# Images are stored as uint8 [N, 28, 28]; the CNN wants float32 [N, 1, 28, 28] in 0-1
train_images = train_data["images"].unsqueeze(1).float() / 255
val_images = val_data["images"].unsqueeze(1).float() / 255

train_loader = DataLoader(TensorDataset(train_images, train_data["labels"]), batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))
validation_loader = DataLoader(TensorDataset(val_images, val_data["labels"]), batch_size=64, shuffle=False, pin_memory=(device.type == "cuda"))

cnn = CNN().to(device)
cnn.train()
optimizer = optim.Adam(cnn.parameters(), lr=0.0005)

def validate():

    # Switch to eval mode
    cnn.eval()

    total_loss = 0
    batches = 0
    correct = 0
    with torch.no_grad():
        for x, y in validation_loader:

            inputs = x.to(device, non_blocking=True)
            labels = y.to(device, non_blocking=True)      

            logits = cnn(inputs)

            loss = LOSS_FUNCTION(logits, labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total_loss += loss.item()
            batches += 1

    cnn.train()
    calc_loss = total_loss / batches
    accuracy = (correct / len(validation_loader.dataset)) * 100
    return calc_loss, accuracy


# Everything update_plot() needs lives in one place: (step, value) pairs plus the step counter
history = {"train_loss": [], "val_loss": [], "val_acc": [], "step": 0}

fig, (ax, ax_acc) = plt.subplots(1, 2, figsize=(16, 6))

def update_plot(history):
    ax.clear()
    ax.plot([s for s, _ in history["train_loss"]], [l for _, l in history["train_loss"]], alpha=0.7, label="train")
    ax.plot([s for s, _ in history["val_loss"]], [l for _, l in history["val_loss"]], marker="o", label="val")
    ax.set(xlabel="step", ylabel="loss", title=f"Loss, step {history['step']}")
    ax.legend()
    ax.grid(alpha=0.3)

    ax_acc.clear()
    ax_acc.plot([s for s, _ in history["val_acc"]], [a for _, a in history["val_acc"]], marker="o", color="tab:green")
    ax_acc.set(xlabel="step", ylabel="val accuracy (%)", title=f"Val accuracy, step {history['step']}")
    ax_acc.grid(alpha=0.3)
    try:
        fig.savefig(PLOT_FILE)
    except OSError as error:  # a locked image shouldn't stop training
        print(f"Couldn't update the plot: {error}")

def train():
    best = float("inf")

    for epoch in range(EPOCHS):
        for x, y in train_loader:
            history["step"] += 1

            optimizer.zero_grad()

            inputs = x.to(device, non_blocking=True)
            labels = y.to(device, non_blocking=True)

            logits = cnn(inputs)

            loss = LOSS_FUNCTION(logits, labels)

            loss.backward()

            optimizer.step()

            if history["step"] % 25 == 0:
                history["train_loss"].append((history["step"], loss.item()))
                update_plot(history)

        # Validate every epoch!
        val_loss, val_acc = validate()
        history["val_loss"].append((history["step"], val_loss))
        history["val_acc"].append((history["step"], val_acc))
        if val_loss < best:
            best = val_loss
            torch.save(cnn.state_dict(), CHECKPOINT_FILE)
        print(f"epoch {epoch + 1}/{EPOCHS}  val loss {val_loss:.4f}  val acc {val_acc:.2f}%  best {best:.4f}")
        update_plot(history)

if __name__ == "__main__":
    train()
