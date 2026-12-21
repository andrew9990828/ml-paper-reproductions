# =============================================================================
# Skeleton of: train.py   (fill in every TODO, then delete its raise line)
#
# The same training loop as any other:
#   1. Load data
#   2. Batch data
#   3. Pass through the CNN
#   4. Loss? Right prediction?
#   5. Backprop calculates gradients
#   6. Feed those gradients to an optimizer
#   7. Keep training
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
RUN_NAME = "my_first_run"  # change per run so earlier runs aren't overwritten
CHECKPOINT_FILE = project_dir / "data" / "weights" / f"{RUN_NAME}.pt"
CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
PLOT_FILE = project_dir / "plots" / f"{RUN_NAME}.png"
PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# TODO 1: torch.load the training and validation files. Each is a dict:
# "images" is uint8 [N, 28, 28] and "labels" is [N].
# The CNN needs float32 [N, 1, 28, 28] with values from 0 to 1. Add the
# channel dimension (unsqueeze), convert to float, and divide by 255.
# Skip any of these and the first conv layer will complain, or train badly.
# Wrap images and labels in a TensorDataset, then make train_loader and
# validation_loader with DataLoader(batch_size=64). Shuffle the TRAINING
# loader only. pin_memory=True helps only when device.type == "cuda".
raise NotImplementedError("TODO: load the data and build the loaders")

# TODO 2: Build CNN() and move IT to the device too, not just the batches.
# Put it in train() mode and create an Adam optimizer with lr=0.0005.
raise NotImplementedError("TODO: create the model and optimizer")


def validate():
    # TODO 3: Switch to eval() AND use no_grad(). Loop over validation_loader,
    # move x/y to the device, get the scores, compute LOSS_FUNCTION.
    # Accuracy: the largest score in each row is the prediction
    # (argmax over dim=1). Count how many match the labels.
    # Divide the count by the number of IMAGES, not the number of batches.
    # Return (average loss, accuracy as a percentage, e.g. 98.6).
    # Put the model back into train() mode before you return.
    raise NotImplementedError("TODO: return (validation loss, validation accuracy %)")


# Everything update_plot() needs lives in one place: (step, value) pairs plus
# the step counter. Given to you.
history = {"train_loss": [], "val_loss": [], "val_acc": [], "step": 0}

fig, (ax, ax_acc) = plt.subplots(1, 2, figsize=(16, 6))


def update_plot(history):
    """Given to you: redraw the curves and overwrite the PNG."""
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

    # TODO 4: Loop over EPOCHS, then over train_loader batches:
    # add one to history["step"] -> zero gradients -> move x/y to the device ->
    # forward -> loss -> backward -> optimizer step.
    # The loss takes the RAW scores. Don't apply softmax first.
    # Every 25 steps, append (step, loss.item()) to history["train_loss"] and
    # call update_plot(history).
    # Start by overfitting ONE batch. Does its loss actually go down?

    # TODO 5: After every epoch, call validate() and append (step, value) to
    # history["val_loss"] and history["val_acc"]. Whenever the validation loss
    # beats `best`, update best and save the model's state_dict to
    # CHECKPOINT_FILE. Print the epoch, val loss, val accuracy, and best loss.
    # Call update_plot(history) again at the end of the epoch.
    raise NotImplementedError("TODO: build the training loop")


if __name__ == "__main__":
    train()
