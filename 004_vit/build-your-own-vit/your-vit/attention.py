##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         build-your-own-vit/your-vit/attention.py
# Description:  Build-your-own ViT 1a: multi-head attention (TODO 1-3)
##############################################################################

"""Part 1a: multi-head self-attention, the big new idea compared to a CNN.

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

Fill in TODO 1-3, then check with: python build-your-own-vit/your-vit/attention.py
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
        # TODO 1: cut the last dimension into H pieces, then move H next to B.
        #   a) reshape   [B, N, D]    -> [B, N, H, d]
        #   b) transpose [B, N, H, d] -> [B, H, N, d]
        raise NotImplementedError("TODO 1: write split_heads")

    def attention_weights(self, q, k):
        """Two [B, H, N, d] -> [B, H, N, N], where each row adds up to 1."""
        # TODO 2: how much should each token attend to each other token?
        #   a) score every query against every key: q @ (k with its last two dims swapped)
        #   b) divide by the square root of d, so the softmax doesn't saturate
        #   c) softmax, so each query's scores over all the keys add up to 1
        raise NotImplementedError("TODO 2: write attention_weights")

    def forward(self, x):
        """[B, N, D] -> [B, N, D]"""
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        weights = self.attention_weights(q, k)
        self.last_weights = weights.detach()
        weights = self.dropout(weights)

        # TODO 3: use the weights, then join the heads back together.
        #   a) weighted average of the values: weights @ v   -> [B, H, N, d]
        #   b) undo split_heads: transpose, then reshape     -> [B, N, D]
        #      (after a transpose you need .reshape, because .view will error)
        #   c) pass the result through self.out
        raise NotImplementedError("TODO 3: finish forward")
        # (self.dropout goes on the output of self.out, as well as on the weights above)


# ---------------------------------------------------------------------------
# Checks. You don't need to edit anything below here.
# ---------------------------------------------------------------------------


def run_checks(checks):
    """Run each check in order and stop at the first one that isn't passing."""
    for name, check in checks:
        try:
            check()
        except NotImplementedError as todo:
            print(f"[todo] {name}  <- you are here ({todo})")
            return False
        except Exception as error:
            print(f"[fail] {name}: {type(error).__name__}: {error}")
            return False
        print(f"[ ok ] {name}")
    return True


def check_split_heads():
    x = torch.randn(2, 65, 192)
    out = MultiHeadAttention().split_heads(x)
    assert out.shape == (2, 3, 65, 64), f"expected [2, 3, 65, 64], got {list(out.shape)}"
    for head in range(3):
        piece = x[:, :, head * 64 : (head + 1) * 64]
        assert torch.equal(out[:, head], piece), "right shape, wrong order. Reshape before you transpose"


def check_weights():
    q, k = torch.randn(2, 3, 65, 64), torch.randn(2, 3, 65, 64)
    weights = MultiHeadAttention().attention_weights(q, k)
    assert weights.shape == (2, 3, 65, 65), f"expected [2, 3, 65, 65], got {list(weights.shape)}"
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3, 65)), "rows don't add up to 1. Check the softmax dim"

    # PyTorch's own attention returns the weights themselves when the values are an identity matrix.
    identity = torch.eye(65).expand(2, 3, 65, 65)
    expected = nn.functional.scaled_dot_product_attention(q, k, identity)
    assert torch.allclose(weights, expected, atol=1e-5), "wrong values. Check the scaling and which of q or k is swapped"


def check_forward():
    attention, x = MultiHeadAttention().eval(), torch.randn(2, 65, 192)
    out = attention(x)
    assert out is not None, "forward returned None. Is there a return?"
    assert out.shape == x.shape, f"expected [2, 65, 192], got {list(out.shape)}"

    q, k, v = (attention.split_heads(layer(x)) for layer in (attention.query, attention.key, attention.value))
    heads = nn.functional.scaled_dot_product_attention(q, k, v)
    expected = attention.out(torch.cat(heads.unbind(1), dim=-1))
    assert torch.allclose(out, expected, atol=1e-4), "wrong values. Check how the heads are joined, and self.out"


CHECKS = [
    ("1. split heads", check_split_heads),
    ("2. attention weights", check_weights),
    ("3. attention output", check_forward),
]

if __name__ == "__main__":
    if run_checks(CHECKS):
        print("\nAttention works. Next: python build-your-own-vit/your-vit/model.py")
