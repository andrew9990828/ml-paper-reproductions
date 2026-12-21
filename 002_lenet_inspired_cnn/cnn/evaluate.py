# =============================================================================
# Author: Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 12/21/26
# File: evaluate.py
#
# Final evaluation: load the best checkpoint and score it on the MNIST test set.
# Run this once, at the very end. Don't tune anything based on these numbers.
#
# Usage: python cnn/evaluate.py [run_name]      (default: final_run)
# =============================================================================
import sys
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from model import CNN

RUN_NAME = sys.argv[1] if len(sys.argv) > 1 else "final_run"

project_dir = Path(__file__).resolve().parent.parent
test_path = project_dir / "data" / "data_sets" / "test" / "test.pt"
checkpoint_path = project_dir / "data" / "weights" / f"{RUN_NAME}.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_data = torch.load(test_path)
# uint8 [N, 28, 28] -> float32 [N, 1, 28, 28] in 0-1, same as training
test_images = test_data["images"].unsqueeze(1).float() / 255
test_loader = DataLoader(TensorDataset(test_images, test_data["labels"]), batch_size=256, shuffle=False)

cnn = CNN().to(device)
cnn.load_state_dict(torch.load(checkpoint_path, map_location=device))
cnn.eval()

loss_function = nn.CrossEntropyLoss(reduction="sum")
total_loss = 0
correct = 0
class_correct = torch.zeros(10)
class_total = torch.zeros(10)

with torch.no_grad():
    for x, y in test_loader:
        inputs = x.to(device)
        labels = y.to(device)

        logits = cnn(inputs)
        total_loss += loss_function(logits, labels).item()

        hits = logits.argmax(dim=1) == labels
        correct += hits.sum().item()
        for digit in range(10):
            mask = labels == digit
            class_total[digit] += mask.sum().item()
            class_correct[digit] += hits[mask].sum().item()

n = len(test_loader.dataset)
print(f"checkpoint: {checkpoint_path.name}")
print(f"test loss {total_loss / n:.4f}  test acc {correct / n:.2%}  ({correct}/{n})")
print("per-digit accuracy:")
for digit in range(10):
    print(f"  {digit}: {class_correct[digit] / class_total[digit]:.2%}")
