##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         vit/attention.py
# Description:  Multi-head self-attention for the ViT (reference version).
##############################################################################

"""Multi-head self-attention, the big new idea compared to a CNN.

A convolution mixes each pixel with its neighbors. Attention lets every token look at
every other token and learn which ones matter. Each token makes three vectors:

    query (Q)  what am I looking for?
    key   (K)  what do I contain?
    value (V)  what do I pass on if someone attends to me?

A token compares its query with every key, turns those scores into percentages,
then takes that weighted average of the values.

Shape letters:
    B  batch size       256
    N  tokens           65   (64 patches + CLS)
    D  token size       192
    H  heads            3
    d  size per head    64   (D / H)
"""

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, dim=192, num_heads=3, dropout=0.1):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must divide evenly by num_heads")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)  # mixes what the heads found
        self.dropout = nn.Dropout(dropout)

        self.last_weights = None  # saved so we can draw attention maps later

    def split_heads(self, x):
        """[B, N, D] -> [B, H, N, d]"""
        B, N, D = x.shape
        H = self.num_heads
        d = self.head_dim
        x = x.reshape(B, N, H, d)
        x = x.permute(0, 2, 1, -1)
        return x
        

    def attention_weights(self, q, k):
        """Two [B, H, N, d] -> [B, H, N, N], where each row adds up to 1."""
        B, H, N, d = q.shape
        weights = q @ k.transpose(dim0=-1, dim1=-2)
        scaled_weights = weights / d**0.5
        return torch.softmax(scaled_weights, dim=-1)

    def forward(self, x):
        """[B, N, D] -> [B, N, D]"""
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        weights = self.attention_weights(q, k)
        self.last_weights = weights.detach()
        weights = self.dropout(weights)

        attention = weights @ v # -> [B, H, N, d]
        attention = attention.permute(0, 2, 1, -1)  # -> [B, N, H, d]
        context_embs = attention.flatten(start_dim=-2, end_dim=-1) # -> [B, N, D]
        return self.dropout(self.out(context_embs))  # -> concat on the last dim before doesnt mix the
        # relationships around, one output proj does
