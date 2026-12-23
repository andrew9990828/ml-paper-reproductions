##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         build-your-own-vit/your-vit/model.py
# Description:  Build-your-own ViT 1b: patches, CLS, block, ViT (TODO 4-7)
##############################################################################

"""Part 1b: the Vision Transformer.

    image               [B, 3, 64, 64]
      -> PatchEmbedding [B, 64, 192]     TODO 4
      -> Embeddings     [B, 65, 192]     TODO 5  (CLS token + positions)
      -> Block x 6      [B, 65, 192]     TODO 6
      -> ViT head       [B, classes]     TODO 7

TODO 4 and 5 don't need attention, so you can do them before or after attention.py.

Check with: python build-your-own-vit/your-vit/model.py
"""

import torch
from torch import nn

from attention import MultiHeadAttention, run_checks  # your attention.py, next to this file


class PatchEmbedding(nn.Module):
    """Turn the image into a sequence of patch tokens."""

    def __init__(self, image_size=64, patch_size=8, in_channels=3, dim=192):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2

        # A conv that jumps a whole patch at a time, so every patch becomes one vector.
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images):
        """[B, 3, 64, 64] -> [B, 64, 192]"""
        # TODO 4:
        #   a) self.proj                          -> [B, 192, 8, 8]  (a CNN feature map)
        #   b) flatten the 8x8 grid into one dim  -> [B, 192, 64]
        #   c) put the tokens before the features -> [B, 64, 192]
        raise NotImplementedError("TODO 4: write PatchEmbedding.forward")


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
        # TODO 5:
        #   a) copy the CLS token for each image: .expand -> [B, 1, 192]
        #   b) concatenate it in front of the patches     -> [B, 65, 192]
        #   c) add the positions (add, don't concatenate)
        #   d) apply self.dropout
        raise NotImplementedError("TODO 5: write Embeddings.forward")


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
        # TODO 6: two skip connections, just like a ResNet.
        #   a) normalize x with norm1, run attention on that, add the result to x
        #   b) normalize the new x with norm2, run the mlp on that, add the result to x
        raise NotImplementedError("TODO 6: write Block.forward")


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
        # TODO 7: put it all together.
        #   a) patch_embedding, then embeddings
        #   b) through every block, in order
        #   c) self.norm
        #   d) give only the CLS token (token 0) to self.head
        #      (no softmax, because cross_entropy does that for you)
        raise NotImplementedError("TODO 7: write ViT.forward")


# ---------------------------------------------------------------------------
# Checks. You don't need to edit anything below here.
# ---------------------------------------------------------------------------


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


CHECKS = [
    ("4. patch embedding", check_patches),
    ("5. CLS token and positions", check_embeddings),
    ("6. transformer block", check_block),
    ("7. full ViT", check_vit),
]

if __name__ == "__main__":
    if run_checks(CHECKS):
        print(f"\nThe ViT works: {sum(p.numel() for p in ViT().parameters()):,} parameters")
        print("Next: python build-your-own-vit/your-vit/train.py")
