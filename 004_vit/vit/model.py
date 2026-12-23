##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         vit/model.py
# Description:  The Vision Transformer: patches, CLS, blocks, head.
##############################################################################

import torch
from torch import nn

if __package__:  # imported as vit.model
    from .attention import MultiHeadAttention
else:  # run directly as a script
    from attention import MultiHeadAttention


class PatchEmbedding(nn.Module):
    """Turn the image into a sequence of patch tokens."""

    def __init__(self, image_size=64, patch_size=8, in_channels=3, dim=192):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2

        # A conv that jumps a whole patch at a time, so every patch becomes one vector.
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images):
        """[B, 3, 64, 64] -> [B, 64, 192]"""
        x = self.proj(images)   # -> [B, 192, 8, 8]
        x = x.flatten(start_dim=-2, end_dim=-1) # -> [B, 192, 64]
        B, F, T = x.shape
        x = x.permute(0, 2, 1)
        return x


class Embeddings(nn.Module):
    """Add the CLS token and the positions."""

    def __init__(self, num_patches=64, dim=192, dropout=0.0):
        super().__init__()
        # CLS is a learnable blank token that collects a summary of the image.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))

        # Attention ignores order, so each slot learns a vector that says "I am here".
        self.positions = nn.Parameter(torch.zeros(1, num_patches + 1, dim))

        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.positions, std=0.02)

    def forward(self, patches):
        """[B, 64, 192] -> [B, 65, 192]"""
        B = patches.shape[0]
        cls = self.cls_token.expand(B, -1, -1) # [1, 1, D] to [B, 1, D] 

        tokens = torch.cat((cls, patches), dim=1) # [B, 1, D] cat [B, 64, D] -> [B, 65, D]
        tokens = self.positions + tokens
        return self.dropout(tokens)


class Block(nn.Module):
    """Attention lets the tokens talk, then the MLP lets each one think on its own."""

    def __init__(self, dim=192, num_heads=3, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """[B, 65, 192] -> [B, 65, 192]"""
        x_prev1 = x

        x1 = self.norm1(x)
        res1 = self.attention(x1)

        x2_prev = x_prev1 + res1

        x2 = self.norm2(x2_prev)
        res2 = self.mlp(x2)

        out = x2_prev + res2

        return out


class ViT(nn.Module):
    def __init__(
        self,
        num_classes=10,
        image_size=64,
        patch_size=8,
        in_channels=3,
        dim=192,
        depth=6,
        num_heads=3,
        mlp_ratio=4,
        dropout=0.0,
    ):
        super().__init__()
        self.patch_embedding = PatchEmbedding(image_size, patch_size, in_channels, dim)
        self.embeddings = Embeddings(self.patch_embedding.num_patches, dim, dropout)
        self.blocks = nn.ModuleList([Block(dim, num_heads, mlp_ratio, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)  # the only layer we swap for fine-tuning

    def forward(self, images):
        """[B, 3, 64, 64] -> [B, classes]"""
        patch_emb = self.patch_embedding(images)
        x = self.embeddings(patch_emb)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return self.head(x[:, 0, :])
