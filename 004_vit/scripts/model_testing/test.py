##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/model_testing/test.py
# Description:  Score EuroSAT weights on the test set: loss and perplexity.
##############################################################################

import sys
import torch
import torch.nn as nn
import math

from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_dir))           

from vit.dataset import get_test_loader        
from vit.model import ViT

model_weights = project_dir / "data" / "weights" / "eurosat_run3_shift_best.pt"

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Testing on {device}")

loss_function = nn.CrossEntropyLoss(reduction="sum")

test_loader = get_test_loader()
saved_weights = torch.load(model_weights, map_location="cpu", weights_only=True)
model = ViT(num_classes=10)
model.load_state_dict(saved_weights)
model.to(device)
model.eval()

total_loss = 0
with torch.no_grad():
    for x, y in test_loader:
        inputs = x.to(device)
        targets = y.to(device)

        logits = model(inputs)

        loss = loss_function(logits, targets)

        total_loss += loss.item()

mean = total_loss / len(test_loader.dataset)
perplexity = math.exp(mean)
print(f"Perplexity across {len(test_loader.dataset)} images with weights \"{model_weights}\" is : {perplexity}")
print(f"Loss: {mean}")