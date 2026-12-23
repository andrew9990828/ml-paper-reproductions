# =======================================================================
# My GPT from scratch - Fine-tuning loop
#
# Author: Andrew Bieber <andrewbieber.work@gmail.com>
# Last Updated: December 22, 2026
#
# File: finetune.py
#
# Description:
# The same idea as every training loop we've written, but we start from
# the pretrained GPT instead of random weights. One mode trains only the
# LoRA adapters, the other trains every weight, so the two can be
# compared fairly.
#
# Mental Model:
#   1. Load the pretrained GPT from 000_base_gpt
#   2. LoRA mode: freeze everything, insert adapters
#      Full mode: leave every weight trainable
#   3. Give the optimizer only the parameters that require gradients
#   4. Zero grads -> forward -> loss -> backward -> step
#   5. Validate, log, and save (adapter only for LoRA)
# =======================================================================

import sys
from pathlib import Path
from time import perf_counter

import tiktoken
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# The base GPT and data code live in 000_base_gpt/gpt, not next to this file.
# That folder has to be on the path BEFORE the imports below. model.py also
# does `from attention import ...`, which is why we add the folder itself.
REPO_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(REPO_DIR / "000_base_gpt" / "gpt"))

from dataset import GPTDataSet
from model import AndrewsGPT

# Our LoRA layer and helpers (same folder as this file)
from lora_layer import LoRALinear, freeze, inject_lora, count_params

# ===================================================================
# CONFIGS
# ===================================================================
MODE = None
R = None
ALPHA = None
LR = None
BATCH_SIZE = None
EPOCHS = None
VALIDATE_EVERY = None
VAL_BATCHES = None

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
PRETRAINED_WEIGHTS_PATH = PROJECT_DIR / "000_base_gpt" / "checkpoints" / "pretrained-final.pt"
# ===================================================================
# END CONFIGS
# ===================================================================

# Load the model
pretrained_weights = torch.load(PRETRAINED_WEIGHTS_PATH, map_location="cpu", weights_only=True)
GPT_CONFIG = pretrained_weights["config"]
model = AndrewsGPT(GPT_CONFIG)
model.load_state_dict(pretrained_weights["model_state_dict"])