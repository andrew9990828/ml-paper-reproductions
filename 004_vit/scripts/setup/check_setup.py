##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/setup/check_setup.py
# Description:  Check that PyTorch can train on the GPU.
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Step 1: check that PyTorch can train on the GPU."""

import sys

import matplotlib
import torch
import torchvision


def main():
    print(f"Python       {sys.version.split()[0]} ({sys.executable})")
    print(f"PyTorch      {torch.__version__}")
    print(f"torchvision  {torchvision.__version__}")
    print(f"matplotlib   {matplotlib.__version__}")

    if not torch.cuda.is_available():
        sys.exit("No GPU found. Is the .venv interpreter selected?")

    device = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(device)
    print(f"GPU          {gpu.name}, {gpu.total_memory / 1024**3:.1f} GB")

    # One tiny training step: forward, loss, backward, update.
    model = torch.nn.Linear(16, 4).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda")  # stops small fp16 gradients rounding to zero

    x = torch.randn(8, 16, device=device)
    y = torch.randint(0, 4, (8,), device=device)

    # autocast picks fp16 for the operations where it is safe and faster.
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    if not torch.isfinite(loss):
        sys.exit("The fp16 training step gave an invalid loss.")

    print(f"Train step   OK (input {list(x.shape)} -> output {list(logits.shape)}, {logits.dtype})")
    print("\nSetup is ready.")


if __name__ == "__main__":
    main()
