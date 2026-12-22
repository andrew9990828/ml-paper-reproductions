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

# Our LoRA layer and helpers
from lora_layer import LoRALinear

# The base GPT and data code live in 000_base_gpt/gpt
from dataset import GPTDataSet
from model import AndrewsGPT
from torch.utils.data import DataLoader

import sys
from pathlib import Path
from time import perf_counter

import tiktoken
import torch
import torch.nn as nn
import torch.optim as optim

# ===================================================================
# CONFIGS
# ===================================================================
mode = "lora"
