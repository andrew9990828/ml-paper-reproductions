# =============================================================================
# Skeleton of: evaluate.py   (fill in every TODO, then delete its raise line)
#
# Final evaluation: load the best checkpoint and score it on the MNIST test
# set. Run this once, at the very end. Don't tune anything based on these
# numbers.
#
# Usage: python cnn/evaluate.py [run_name]      (default: my_first_run)
# =============================================================================
import sys
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from model import CNN

RUN_NAME = sys.argv[1] if len(sys.argv) > 1 else "my_first_run"

project_dir = Path(__file__).resolve().parent.parent
test_path = project_dir / "data" / "data_sets" / "test" / "test.pt"
checkpoint_path = project_dir / "data" / "weights" / f"{RUN_NAME}.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TODO 1: Load test_path and build test_loader (batch_size=256, shuffle=False).
# It must use the SAME preprocessing as training: float32, [N, 1, 28, 28],
# divided by 255.
raise NotImplementedError("TODO: build the test loader")

# TODO 2: Build CNN() and load the saved weights into it with
# load_state_dict(torch.load(checkpoint_path, map_location=device)).
# Move it to the device and switch to eval().
raise NotImplementedError("TODO: load the checkpoint")

# TODO 3: With no_grad(), go through test_loader and total up:
#   - the loss over every image (the last batch can be smaller, so don't just
#     average the batch averages; CrossEntropyLoss(reduction="sum") helps)
#   - how many predictions were right, overall AND for each digit 0-9
# Print the test loss, the test accuracy, and the accuracy for each digit.
# Which digit is hardest? Don't change the model because of what you see.
# This set is for reporting, not for tuning.
raise NotImplementedError("TODO: evaluate the checkpoint on the test set")
