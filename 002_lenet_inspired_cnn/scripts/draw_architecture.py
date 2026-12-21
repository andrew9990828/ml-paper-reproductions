# =============================================================================
# Author: Andrew Bieber <andrewbieber.work@gmail.com> & Claude Sonnet 5.5
# Last updated: 12/21/26
# File: draw_architecture.py
#
# Draws architecture.svg / architecture.png for the CNN in cnn/model.py.
# Same visual style as base_gpt/architecture.svg: read from bottom to top,
# blue boxes are operations, green boxes are outputs, grey is the input.
#
# Usage: python scripts/draw_architecture.py
# NOTE: This is entirely delegated to Claude
# =============================================================================
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1]

# Palette copied from the GPT diagram
INK, MUTED, ARROW, EDGE = "#152b40", "#526578", "#61788d", "#b8cada"
OP, OUT, INPUT, GROUP = "#e8f1fa", "#e5f4ef", "#f5f6f8", "#f3f7fb"

W, H = 864, 1090
CX = 300           # center line of the diagram
BOX_W = 290        # width of an operation box
GROUP_X0, GROUP_X1 = 110, 490
NOTE_X = 540       # left edge of the side notes

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)  # y grows downward, like the SVG
ax.axis("off")


def box(top, height, lines, fill, width=BOX_W):
    ax.add_patch(FancyBboxPatch(
        (CX - width / 2, top), width, height,
        boxstyle="round,pad=0,rounding_size=9", fc=fill, ec=EDGE, lw=1.2, zorder=2))
    ax.text(CX, top + height / 2, "\n".join(lines), ha="center", va="center",
            fontsize=12, color=INK, zorder=3, linespacing=1.15)
    return top, top + height


def group(top, bottom, title, subtitle):
    ax.add_patch(FancyBboxPatch(
        (GROUP_X0, top), GROUP_X1 - GROUP_X0, bottom - top,
        boxstyle="round,pad=0,rounding_size=14", fc=GROUP, ec=EDGE, lw=1.5, zorder=1))
    # Left-aligned so the arrow down the middle never crosses the text
    ax.text(GROUP_X0 + 18, top + 24, title, ha="left", va="center", fontsize=13,
            fontweight="bold", color=INK, zorder=3)
    ax.text(GROUP_X0 + 18, top + 42, subtitle, ha="left", va="center", fontsize=10,
            color=MUTED, zorder=3)


def arrow_up(y_from, y_to):
    ax.annotate("", xy=(CX, y_to), xytext=(CX, y_from), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.5,
                                shrinkA=0, shrinkB=0, mutation_scale=13))


def note(top, title, body):
    ax.text(NOTE_X, top, title, fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(NOTE_X, top + 22, "\n".join(body), fontsize=11, color=MUTED, va="top",
            linespacing=1.4)


# ---- Header -----------------------------------------------------------------
ax.text(43, 47, "ANDREW'S CNN", fontsize=27, fontweight="bold", color=INK, va="center")
ax.text(43, 75, "A LeNet-inspired digit classifier, built from scratch in PyTorch",
        fontsize=13, color=MUTED, va="center")
ax.text(43, 101, "READ FROM BOTTOM TO TOP", fontsize=10, fontweight="bold",
        color=MUTED, va="center")

# ---- Layout, top of the page = end of the network ---------------------------
GAP = 26

logits = box(135, 40, ["Digit scores  [B, 10]"], OUT)

# Classifier head
g_head_top = 205
linear = box(g_head_top + 60, 48, ["Linear layer", "1,568 → 10"], OP)
flatten = box(linear[1] + GAP, 48, ["Flatten", "[B, 32, 7, 7] → [B, 1,568]"], OP)
g_head_bot = flatten[1] + 16
group(g_head_top, g_head_bot, "CLASSIFIER", "Flatten, then linear")

# Convolution block 2
g2_top = g_head_bot + 24
pool2 = box(g2_top + 60, 48, ["Max pool 2×2", "[B, 32, 14, 14] → [B, 32, 7, 7]"], OP)
relu2 = box(pool2[1] + GAP, 30, ["ReLU"], OP)
conv2 = box(relu2[1] + GAP, 48, ["Conv 3×3, 16 → 32, padding 1", "[B, 16, 14, 14] → [B, 32, 14, 14]"], OP)
g2_bot = conv2[1] + 16
group(g2_top, g2_bot, "CONV BLOCK 2", "Conv, ReLU, pool")

# Convolution block 1
g1_top = g2_bot + 24
pool1 = box(g1_top + 60, 48, ["Max pool 2×2", "[B, 16, 28, 28] → [B, 16, 14, 14]"], OP)
relu1 = box(pool1[1] + GAP, 30, ["ReLU"], OP)
conv1 = box(relu1[1] + GAP, 48, ["Conv 3×3, 1 → 16, padding 1", "[B, 1, 28, 28] → [B, 16, 28, 28]"], OP)
g1_bot = conv1[1] + 16
group(g1_top, g1_bot, "CONV BLOCK 1", "Conv, ReLU, pool")

image = box(g1_bot + 24, 40, ["Image  [B, 1, 28, 28]"], INPUT)

# ---- Arrows (drawn from the lower box up into the box above it) -------------
stack = [image, conv1, relu1, pool1, conv2, relu2, pool2, flatten, linear, logits]
for lower, upper in zip(stack, stack[1:]):
    arrow_up(lower[0], upper[1])

# ---- Side notes -------------------------------------------------------------
note(logits[0] - 4, "Scores, not probabilities", [
    "One score per digit, 0 to 9.",
    "The largest score is the prediction.",
    "Softmax happens inside the loss",
    "function while training.",
])
note(g_head_top + 30, "Classifier head", [
    "Flattens the 32 feature maps",
    "(32 × 7 × 7 = 1,568 values) and",
    "maps them straight to 10 scores.",
])
note(g2_top + 30, "Convolution block 2", [
    "Combines the 16 simple feature",
    "maps into 32 richer ones, then",
    "halves the size again to 7 × 7.",
])
note(g1_top + 30, "Convolution block 1", [
    "16 filters of 3 × 3 slide over the",
    "image. Padding 1 keeps it 28 × 28;",
    "pooling halves it to 14 × 14.",
    "ReLU zeroes out negative values.",
])
note(g1_bot - 120, "Model size", [
    "20,490 parameters",
    "conv1 160 · conv2 4,640 · linear 15,690",
    "No dropout. Adam, lr 0.0005, 10 epochs.",
    "Test accuracy: 98.80% on MNIST.",
])
note(image[0] - 4, "Input", [
    "Grayscale MNIST digit. Pixels are",
    "divided by 255, so values are 0 to 1.",
])

# ---- Footer -----------------------------------------------------------------
ax.text(43, H - 44, "B = batch size", fontsize=11, color=MUTED, va="center")
ax.text(43, H - 22, "Architecture follows model.py. Diagram drawn with matplotlib "
        "(scripts/draw_architecture.py).", fontsize=9, color=MUTED, va="center")

fig.savefig(OUT_DIR / "architecture.svg")
fig.savefig(OUT_DIR / "architecture.png", dpi=160)
print("saved", OUT_DIR / "architecture.svg", "and architecture.png")
