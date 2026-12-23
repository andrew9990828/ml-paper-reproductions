##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/setup/check_model.py
# Description:  Self-checks for the ViT in vit/ (attention, then the model).
# NOTE: Claude Opus 5.5 helped draft this script
##############################################################################

"""Check that the ViT in vit/ is built correctly.

    python scripts/setup/check_model.py

Runs 7 checks, in order, and stops at the first one that isn't passing:
    1-3  vit/attention.py   split heads, attention weights, attention output
    4-7  vit/model.py       patch embedding, CLS token and positions, transformer block, full ViT

Each check compares a piece of the model against a known answer (PyTorch's own attention, hand-built inputs,
stand-in layers). No data and no GPU are needed.
"""

import sys
from pathlib import Path

import torch
from torch import nn

project_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_dir))

from vit.attention import MultiHeadAttention
from vit.model import Block, Embeddings, PatchEmbedding, ViT


def run_checks(checks):
    """Run each check in order and stop at the first one that isn't passing."""
    for name, check in checks:
        try:
            check()
        except Exception as error:
            print(f"[fail] {name}: {type(error).__name__}: {error}")
            return False
        print(f"[ ok ] {name}")
    return True


# ---- attention (vit/attention.py) ----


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


ATTENTION_CHECKS = [
    ("1. split heads", check_split_heads),
    ("2. attention weights", check_weights),
    ("3. attention output", check_forward),
]


# ---- the model (vit/model.py) ----


def check_patches():
    layer = PatchEmbedding()
    image = torch.zeros(1, 3, 64, 64)
    before = layer(image)
    assert before is not None, "forward returned None. Is there a return?"
    assert before.shape == (1, 64, 192), f"expected [1, 64, 192], got {list(before.shape)}"

    image[:, :, :8, 8:16] = 1  # top row, second patch
    changed = (layer(image) - before).abs().sum(-1)[0].nonzero().flatten().tolist()
    assert changed == [1], "patches are out of order. Use flatten, then transpose"


def check_embeddings():
    layer, patches = Embeddings().eval(), torch.randn(2, 64, 192)
    out = layer(patches)
    assert out is not None, "forward returned None. Is there a return?"
    assert out.shape == (2, 65, 192), f"expected [2, 65, 192], got {list(out.shape)}"

    without_positions = out - layer.positions
    cls = layer.cls_token.expand(2, 1, 192)
    assert torch.allclose(without_positions[:, :1], cls, atol=1e-5), "token 0 should be CLS + its position"
    assert torch.allclose(without_positions[:, 1:], patches, atol=1e-5), "tokens 1-64 should be patches + positions"

    dropped = Embeddings(dropout=1.0)(patches)
    assert not dropped.any(), "self.dropout isn't being applied"


def check_block():
    block, x = Block().eval(), torch.randn(2, 65, 192) * 3 + 1
    seen = {}

    def stand_in(name):
        class StandIn(nn.Module):
            def forward(self, value):
                seen[name] = value
                return torch.ones_like(value)

        return StandIn()

    block.attention, block.mlp = stand_in("attention"), stand_in("mlp")
    out = block(x)
    assert out is not None, "forward returned None. Is there a return?"
    assert "attention" in seen and "mlp" in seen, "both attention and the mlp must be used"
    assert torch.allclose(seen["attention"], block.norm1(x)), "attention should receive norm1(x)"
    assert torch.allclose(seen["mlp"], block.norm2(x + 1)), "the mlp should receive norm2 of the updated x"
    assert torch.allclose(out, x + 2), "a skip connection is missing"


def check_vit():
    # Part 1: stand-in layers record their input and return random values, to follow the data from step to step.
    def stand_in(name, shape, calls):
        class StandIn(nn.Module):
            def forward(self, value):
                output = torch.randn(shape) + 0 * value.sum()  # new values, same gradient path
                calls.append((name, value.detach().clone(), output.detach().clone()))
                return output

        return StandIn()

    for batch, classes, depth in ((2, 10, 6), (3, 8, 4)):
        model, calls = ViT(num_classes=classes, depth=depth), []
        tokens = (batch, 65, 192)
        model.patch_embedding = stand_in("patch_embedding", (batch, 64, 192), calls)
        model.embeddings = stand_in("embeddings", tokens, calls)
        model.blocks = nn.ModuleList([stand_in(f"block {i}", tokens, calls) for i in range(depth)])
        model.norm = stand_in("norm", tokens, calls)
        model.head = stand_in("head", (batch, classes), calls)

        images = torch.randn(batch, 3, 64, 64, requires_grad=True)
        out = model(images)
        assert out is not None, "forward returned None. Is there a return?"

        names = ["patch_embedding", "embeddings", *[f"block {i}" for i in range(depth)], "norm", "head"]
        called = [name for name, _, _ in calls]
        assert called == names, f"expected the steps {names}, got {called}"

        previous, expected = "the images", images
        for name, value, output in calls:
            if name == "head":
                assert torch.equal(value, expected[:, 0]), "the head should get only the CLS token, after the norm"
            else:
                assert torch.equal(value, expected), f"{name} didn't get {previous}. Check what you pass it"
            previous, expected = f"the output of {name}", output
        assert torch.equal(out, expected), "return the head's output as is, with no softmax"

        assert out.requires_grad, "the output has no gradient. Look for no_grad or detach"
        out.sum().backward()
        assert images.grad is not None, "the gradient is cut between two steps. Look for detach or no_grad"

    # Part 2: the real layers together, where every parameter has to be trainable.
    model = ViT()
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10), f"expected [2, 10], got {list(out.shape)}"
    out.sum().backward()
    unused = [name for name, param in model.named_parameters() if param.grad is None]
    assert not unused, f"these parameters get no gradient, so they can't learn: {unused}"


MODEL_CHECKS = [
    ("4. patch embedding", check_patches),
    ("5. CLS token and positions", check_embeddings),
    ("6. transformer block", check_block),
    ("7. full ViT", check_vit),
]


if __name__ == "__main__":
    if run_checks(ATTENTION_CHECKS) and run_checks(MODEL_CHECKS):
        print(f"\nAll 7 checks passed. The ViT has {sum(p.numel() for p in ViT().parameters()):,} parameters.")
    else:
        sys.exit(1)
