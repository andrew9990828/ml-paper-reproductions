# =======================================================================
# My GPT from scratch - LoRA layer
#
# Author: Andrew Bieber <andrewbieber.work@gmail.com>
# Last Updated: December 22, 2026
#
# File: lora_layer.py
#
# Description:
# The heart of LoRA. Wraps a frozen nn.Linear and adds a trainable
# low-rank branch next to it. Also holds the helpers that freeze the
# GPT, swap the adapters in, count trainable parameters, and merge the
# adapters back into the original weights.
#
# Paper: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
#
# Mental Model:
#   h = W0 x + (alpha / r) * B A x
#     1. W0 is the pretrained weight and stays frozen
#     2. A is [r, d_in] (Gaussian init), B is [d_out, r] (zeros)
#     3. B = 0 means the model starts identical to the pretrained one
#     4. Only A and B get gradients
#     5. After training, W = W0 + (alpha / r) * B A removes any extra latency
# =======================================================================

import math

import torch
import torch.nn as nn




class LoRALinear(nn.Module):
    def __init__(self, base_layer, r, alpha):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.base_layer = base_layer
        self.scaling = self.alpha/self.r
        self.d_in = self.base_layer.in_features
        self.d_out = self.base_layer.out_features
        self.A = nn.Parameter((1/self.d_in**0.5)*torch.randn(r, self.d_in)) # [r, d_in]
        self.B = nn.Parameter(torch.zeros(self.d_out, r))   # [d_out, r]
        # Freeze base_layer params
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        x.shape -> [B, T, d_in], we want to return -> [B, T, d_out]
        """
        A = self.A.T    # [r, d_in] -> [d_in, r]
        xA = x @ A      # [B, T, d_in] @ [d_in, r] -> [B, T, r]
        B = self.B.T    # [d_out, r] -> [r, d_out]
        BAx =  xA @ B   # [B, T, r] @ [r, d_out] -> [B, T, d_out]
        BAx = self.scaling * BAx    # [B, T, d_out]
        return self.base_layer(x) + BAx  # [B, T, d_out]
    
    def merge(self):
        with torch.no_grad():
            res = self.scaling * (self.B @ self.A)
            self.base_layer.weight += res
            # The update now lives in the base weight, so clear B to avoid
            # counting it twice in forward
            self.B.zero_()

# ===================================================================
# HELPERS
# ===================================================================

def freeze(model) -> None:
    """ Freeze all params in the model. """
    for p in model.parameters():
        p.requires_grad = False

def inject_lora(model, r, alpha) -> None:
    """ Here, we're choosing to put LoRA into the Q And V of the attention block """
    for b in model.blocks:
        q = b.attention.queries
        lora = LoRALinear(q, r, alpha)
        b.attention.queries = lora

        v = b.attention.values
        lora = LoRALinear(v, r, alpha)
        b.attention.values = lora

def count_params(model) -> tuple[int, int, float]:
    """ Returns int of how many params are in the model: 
        (int) Total count = LoRA + base_gpt
        (float) LoRA size = LoRA params / base_gpt
    """
    trainable = 0   # Just how many LoRA params there are
    frozen = 0

    for p in model.parameters():
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()

    total_params = trainable + frozen
    percent_size_of_GPT = (trainable / total_params) * 100

    return trainable, total_params, percent_size_of_GPT


