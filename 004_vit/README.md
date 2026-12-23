# Small Vision Transformer: EuroSAT pretraining, Mars fine-tuning

A small ViT (2.7M parameters) written from scratch in PyTorch as a learning project. It is pretrained on EuroSAT
satellite images, then fine-tuned on Mars HiRISE landmarks, with a from-scratch control run to see whether the
pretraining helped.

**Short answer: on this data it did not measurably help the final score.** It only got there faster.
Details and every run's numbers are in [RUNS.md](RUNS.md).

Based on: Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M.,
Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). *An Image is Worth 16x16 Words:
Transformers for Image Recognition at Scale*. ICLR 2021. https://arxiv.org/abs/2010.11929

[Read the paper (PDF)](https://arxiv.org/pdf/2010.11929)

## Results

| Task | Data | Result |
|---|---|---|
| Pretraining | EuroSAT RGB, 10 classes, cleaned split | **93.99% test accuracy** (val 94.50%) |
| Fine-tuning | Mars Landmarks, 8 classes, 82% "Other" | **test macro-F1 0.243** (95% CI 0.205-0.279), accuracy 39.6% |
| Control | Mars, same model from random weights | val macro-F1 0.296 vs. 0.307 for the fine-tune (a tie) |

Always guessing "Other" on Mars scores macro-F1 0.113 and 82.7% accuracy, so the Mars model finds rare classes but
pays for it in accuracy (class-weighted loss). The rare test classes are tiny (Impact Ejecta 8 images, Spider 12,
Dark Dune 16), so per-class numbers are rough. Test sets were each scored once, on one model chosen on val.

## The model

![ViT architecture, read from bottom to top](docs/vit_architecture.svg)

The same thing as shapes:

```
image            [B, 3, 64, 64]
PatchEmbedding   [B, 64, 192]      Conv2d, kernel = stride = 8, out_channels = 192
Embeddings       [B, 65, 192]      CLS token at position 0, learned positions
Block x 6        [B, 65, 192]      pre-norm, 3 heads, MLP ratio 4, GELU
LayerNorm
head on token 0  [B, classes]      logits (no softmax)
```

Attention is written by hand ([vit/attention.py](vit/attention.py)), and the full model before the dropout edits
matched torchvision's `VisionTransformer` to 6.6e-7 with the same weights.

## Build your own

Want to write the ViT yourself instead of reading it? [`build-your-own-vit/`](build-your-own-vit/) is a
fill-in-the-blank version of this model and its training script. Every piece has a check that says what's wrong,
and [hints](build-your-own-vit/your-vit/HINTS.md) that go from a nudge to a toy example. The finished versions are in `vit/`.

## Layout

```
vit/                        the model, data pipeline and EuroSAT training
  attention.py, model.py    the ViT
  dataset.py                loaders, normalization, augmentation
  train.py                  EuroSAT pretraining (set RUN_NAME first)
  evaluate.py               loss, perplexity, accuracy per split
scripts/
  data_handling/            download and split each dataset (eurosat/, mars/)
  setup/                    GPU check, model self-checks, leak check between splits
  model_testing/            Mars fine-tune, final Mars test, EuroSAT test
docs/                       data sources and licenses, architecture diagram
data/                       split report, plus local datasets and weights
plots/                      one plot per run, plus the final Mars test figures
build-your-own-vit/         fill-in-the-blank version of the model and training, with checks
RUNS.md                     run log: every run, score and what was learned
NOTES.md                    what I learned: ViT vs. CNN and GPT, data, overfitting, fine-tuning
```

## Setup

Use Python 3.10. An NVIDIA GPU is strongly recommended (trained on an RTX 2070, 8 GB).
Open PowerShell in `004_vit/` and run all commands in this guide from there.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt     # CUDA 12.6 build of PyTorch
python scripts/setup/check_setup.py           # checks the GPU
```

## Data (not included)

The datasets and weights stay local. You can rebuild the datasets with the commands below.
**The full download, split and cleaning process hasn't been tested from an empty folder** since the data folders
were reorganized.

```powershell
python scripts/data_handling/eurosat/load.py           # EuroSAT download
python scripts/data_handling/eurosat/split.py
python scripts/setup/compare_splits.py --folder data/pretraining/data_sets
python scripts/data_handling/mars/load.py              # Mars download
python scripts/data_handling/mars/split.py
python scripts/setup/compare_splits.py --folder data/fine_tuning/data_sets
```

Warning: the split scripts overwrite the cleaned sets and bring removed images back, so always run `compare_splits.py`
right after. `compare_splits.py` also changes the sets unless you pass `--check`.

**No train data in val or test.** Both datasets contain near-duplicate images (EuroSAT: the same ground shifted a few
pixels under different file names; Mars: overlapping photos, and the published split leaks), so overlaps are grouped
into one set and anything still unsure is removed (7.30% of EuroSAT, 1.29% of Mars). Mars is split by photo site.
The exact tables are in [data/data_splits.md](data/data_splits.md). The check finds *detectable* overlap, not proof of
none: neighboring ground can't be detected, because the RGB files have no coordinates. EuroSAT results are on this cleaned split,
and removing images may make it a bit easier than the raw data.

## Running it

Before training, set `RUN_NAME = "my_run"` in `vit/train.py` and choose a learning rate.
Training starts as soon as the script runs. Use a fresh run name each time and update the paths below to match.

```powershell
python scripts/setup/check_model.py           # the 7 model self-checks

New-Item -ItemType Directory -Force data/weights
python vit/train.py
python vit/evaluate.py data/weights/eurosat_my_run_best.pt
python scripts/model_testing/finetune.py --mode finetune --run-name my_mars_ft --backbone data/weights/eurosat_my_run_best.pt
python scripts/model_testing/finetune.py --mode scratch --run-name my_mars_scratch --full-epochs 100 --full-lr 3e-4
```

`final_mars_test.py` and `evaluate.py --test` are for the final scoring: they use the test set, so run them once,
after choosing a model on val.

## Sources and licenses

- **EuroSAT** (pretraining): Helber, Bischke, Dengel, Borth. MIT license, Copernicus Sentinel terms.
  [docs/citation_pretrain.md](docs/citation_pretrain.md)
- **The ViT design** follows Dosovitskiy et al. (2021), [arXiv:2010.11929](https://arxiv.org/abs/2010.11929).
- **Mars-Bench `mb-landmark_cls`** (fine-tuning), built on the HiRISE labeled data set v3.2. CC BY 4.0.
  [docs/citation.md](docs/citation.md)

## Known limits

- Shift-test cutoffs for the overlap check were calibrated on EuroSAT and reused for Mars.
- The overlap check caught 247 of 260 known EuroSAT overlaps. Unknown overlaps could remain.
- Cleaning removed possible overlaps, not bad images, and labels were never screened.
- EuroSAT and Mars differ a lot (RGB Sentinel-2 vs. grayscale HiRISE at another scale), which is a likely reason the
  pretraining gave no final-score gain here. That reason was not tested.
