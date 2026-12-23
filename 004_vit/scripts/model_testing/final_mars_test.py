##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         scripts/model_testing/final_mars_test.py
# Description:  Final one-pass Mars test: metrics, confusion, attention maps.
##############################################################################

"""FINAL evaluation on the Mars TEST set. One model, one pass, nothing tuned afterwards.

    python scripts/model_testing/final_mars_test.py --weights data/weights/mars_ft_1_best.pt

The model was chosen on val before this was run. This script refuses to run a second time (it checks for its
own output), so the test set can't quietly become a tuning set.

Outputs: plots/mars_final_test.json (every number), plots/mars_final_test.png (confusion matrix and recall),
plots/mars_final_attention.png (what the CLS token looks at, one test image per class).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

project_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_dir))

from vit.dataset import get_test_loader
from vit.model import ViT

parser = argparse.ArgumentParser()
parser.add_argument("--weights", type=Path, required=True)
parser.add_argument("--out-name", default="mars_final_test")
args = parser.parse_args()

out_dir = project_dir / "plots"
result_file = out_dir / f"{args.out_name}.json"
confusion_file = out_dir / f"{args.out_name}.png"
attention_file = out_dir / f"{args.out_name.replace('_test', '')}_attention.png"
for path in (result_file, confusion_file, attention_file):
    if path.exists():
        sys.exit(f"{path} already exists. The test set was already scored. It is spent, so nothing to redo.")

device = "cuda" if torch.cuda.is_available() else "cpu"
loader = get_test_loader("mars")
classes = loader.dataset.classes
num_classes = len(classes)

model = ViT(num_classes=num_classes, dropout=0.1).to(device)
model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
model.eval()  # the model was trained with dropout 0.1, so it must be switched off to score

# One pass over the test set. No augmentation, no gradients.
preds, labels, total_loss = [], [], 0.0
with torch.no_grad():
    for x, y in loader:
        logits = model(x.to(device))
        total_loss += F.cross_entropy(logits, y.to(device), reduction="sum").item()
        preds.append(logits.argmax(1).cpu())
        labels.append(y)
preds, labels = torch.cat(preds), torch.cat(labels)
n = len(labels)


def confusion_of(true, pred):
    return torch.bincount(true * num_classes + pred, minlength=num_classes**2).view(num_classes, num_classes)


def metrics_from(confusion):
    """Same definitions as finetune.py, so test is comparable with val."""
    true_pos = confusion.diag().float()
    per_true = confusion.sum(1).float()
    per_pred = confusion.sum(0).float()
    return {
        "acc": (true_pos.sum() / confusion.sum()).item(),
        "macro_f1": (2 * true_pos / (per_true + per_pred).clamp(min=1)).mean().item(),
        "recall": (true_pos / per_true.clamp(min=1)).tolist(),
        "precision": (true_pos / per_pred.clamp(min=1)).tolist(),
        "support": per_true.long().tolist(),
    }


confusion = confusion_of(labels, preds)
result = metrics_from(confusion)
result.update(loss=total_loss / n, images=n, weights=args.weights.name, classes=classes)

# Always guessing the biggest class, for reference.
majority = int(torch.bincount(labels, minlength=num_classes).argmax())
baseline = metrics_from(confusion_of(labels, torch.full_like(labels, majority)))
result["baseline"] = {"guess": classes[majority], "acc": baseline["acc"], "macro_f1": baseline["macro_f1"]}

# How noisy is this? Resample the test images with replacement and rescore, 2,000 times.
generator = torch.Generator().manual_seed(0)
boot_f1, boot_acc = [], []
for _ in range(2000):
    idx = torch.randint(0, n, (n,), generator=generator)
    m = metrics_from(confusion_of(labels[idx], preds[idx]))
    boot_f1.append(m["macro_f1"])
    boot_acc.append(m["acc"])
boot_f1, boot_acc = torch.tensor(boot_f1), torch.tensor(boot_acc)
result["macro_f1_95ci"] = [boot_f1.quantile(0.025).item(), boot_f1.quantile(0.975).item()]
result["acc_95ci"] = [boot_acc.quantile(0.025).item(), boot_acc.quantile(0.975).item()]
result["confusion"] = confusion.tolist()

print(f"Weights {args.weights.name}, {n} test images")
print(f"loss {result['loss']:.4f}  acc {result['acc']:.2%} (95% CI {result['acc_95ci'][0]:.1%}-{result['acc_95ci'][1]:.1%})")
print(f"macro-F1 {result['macro_f1']:.3f} (95% CI {result['macro_f1_95ci'][0]:.3f}-{result['macro_f1_95ci'][1]:.3f})")
print(f"Always guessing '{classes[majority]}': acc {baseline['acc']:.2%}, macro-F1 {baseline['macro_f1']:.3f}\n")
print(f"{'class':14s} {'images':>6s} {'recall':>7s} {'precision':>9s}")
for i, name in enumerate(classes):
    print(f"{name:14s} {result['support'][i]:6d} {result['recall'][i]:7.1%} {result['precision'][i]:9.1%}")

# Confusion matrix (rows = true class, each row as a share) and recall bars.
fig, (ax_conf, ax_bar) = plt.subplots(1, 2, figsize=(16, 6.5))
share = confusion.float() / confusion.sum(1, keepdim=True).clamp(min=1)
ax_conf.imshow(share, cmap="Blues", vmin=0, vmax=1)
for i in range(num_classes):
    for j in range(num_classes):
        ax_conf.text(j, i, int(confusion[i, j]), ha="center", va="center",
                     color="white" if share[i, j] > 0.5 else "black", fontsize=9)
ax_conf.set(xticks=range(num_classes), yticks=range(num_classes), xlabel="predicted", ylabel="true",
            title="Mars test: confusion matrix (counts, shading = share of true class)")
ax_conf.set_xticklabels(classes, rotation=45, ha="right")
ax_conf.set_yticklabels(classes)
ax_bar.barh(range(num_classes), [r * 100 for r in result["recall"]], color="tab:blue")
for i, (r, s) in enumerate(zip(result["recall"], result["support"])):
    ax_bar.text(r * 100 + 1, i, f"{r:.0%} (n={s})", va="center")
ax_bar.set(yticks=range(num_classes), xlim=(0, 115), xlabel="recall (%)",
           title=f"Per-class recall. macro-F1 {result['macro_f1']:.3f}, acc {result['acc']:.1%}")
ax_bar.set_yticklabels(classes)
ax_bar.invert_yaxis()
ax_bar.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(confusion_file)

# Attention maps: the CLS token's attention to the 64 patches in the LAST block, averaged over the 3 heads.
# Take the first correctly classified test image of each class (if the class has none, the first image of it).
picks = []
for c in range(num_classes):
    of_class = (labels == c).nonzero().flatten()
    right = of_class[preds[of_class] == c]
    picks.append(int((right if len(right) else of_class)[0]))
raw = loader.dataset.images[picks]  # uint8 [8, 3, 64, 64], for display
batch = torch.stack([loader.dataset[i][0] for i in picks]).to(device)
with torch.no_grad():
    shown_logits = model(batch)
weights = model.blocks[-1].attention.last_weights  # [B, heads, 65, 65]
cls_to_patches = weights[:, :, 0, 1:].mean(1).reshape(-1, 1, 8, 8)  # [B, 1, 8, 8]
heat = F.interpolate(cls_to_patches, size=64, mode="bilinear", align_corners=False).squeeze(1).cpu()

fig, axes = plt.subplots(2, num_classes, figsize=(2.4 * num_classes, 5.4))
for k, i in enumerate(picks):
    guess = classes[int(shown_logits[k].argmax())]
    axes[0, k].imshow(raw[k, 0], cmap="gray", vmin=0, vmax=255)
    axes[0, k].set_title(f"true: {classes[int(labels[i])]}\npred: {guess}", fontsize=8)
    axes[1, k].imshow(raw[k, 0], cmap="gray", vmin=0, vmax=255)
    axes[1, k].imshow(heat[k], cmap="inferno", alpha=0.55)
    for row in (0, 1):
        axes[row, k].axis("off")
fig.suptitle("CLS attention in the last block (bright = looked at more), averaged over 3 heads", fontsize=10)
fig.tight_layout()
fig.savefig(attention_file)

result["attention_images"] = picks
result_file.write_text(json.dumps(result, indent=1))
print(f"\nSaved {result_file.name}, {confusion_file.name}, {attention_file.name} in plots/")
