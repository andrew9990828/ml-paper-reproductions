# How the runs went

This is the story of the training runs: what we tried, what happened, and what we decided. The numbers are here so
the writeup can quote them. Plots are in `plots/` (one per run). The Mars runs also saved every epoch's numbers as a
`.json` next to the plot, so the curves can be redrawn.

## Ground rules

- **One change per run**, so a difference has one explanation.
- **Every number is on the validation set** unless it says "test". Each test set was scored exactly once, on one
  model, after we had chosen it.
- The model stayed the same: a ViT with 2,721,226 parameters (6 blocks, 3 heads, width 192, 8x8 patches), batch 256,
  AdamW, 100 epochs (7,900 steps) unless noted.
- EuroSAT val has 2,380 images, so its accuracy is only good to about +-0.9 points (95% margin). Anything smaller
  than that is noise.
- "Val loss" in the EuroSAT runs is the mean of the per-batch losses. Per image it comes out a little lower (run 3:
  0.1712 instead of 0.1820).
- We saved the checkpoint with the lowest val loss, checked every 500 steps.

---

## Part 1: pretraining on EuroSAT

### Run 1: the baseline

No dropout, nothing extra. Val loss was about 0.21 (read off the plot). We never measured its accuracy and didn't
keep its plot or weights. It was just the starting line.

### Run 2: add dropout

Dropout 0.1 everywhere, plus dropout on attention's output. Val loss **0.2099**, accuracy **94.92%**.

The run was overfitting: 99.0% on train against 94.9% on val. When we looked at the mistakes, 55 val images were
wrong at over 90% confidence, and together they made up 58.8% of the val loss. A handful of confidently wrong images
did most of the damage.

Then we moved the val images by 6 pixels, and 4.0% of the predictions changed. Our augmentation was flips and
rotations, and those never move the picture relative to the patch grid, so the model had never seen "the same thing,
shifted a little". That pointed straight at run 3.

### Run 3: random shift

Added a random shift of up to 4 pixels (mirrored at the edges). Val loss **0.1820**, 13% lower than run 2. Accuracy
**94.50%**, 0.4 points lower, which is within noise. So the shift was a real improvement in loss, and we can't claim
any change in accuracy.

The two models disagreed on 142 val images (76 only run 2 got right, 66 only run 3), and 55 images were wrong in both,
which looks like a floor of genuinely ambiguous pictures. Train accuracy for the saved model was 97.3% (run 2:
99.0%), so the shift reduced memorization but didn't close the gap: train loss still ended near 0.05 against about
0.2 on val.

Two things we learned here:
- **The saved checkpoint is the lowest val loss, not the highest accuracy.** Accuracy peaked around 95.2% (step
  6,500, read off the plot), and that step was not the one we saved.
- **A constant learning rate of 3e-4 makes val accuracy zigzag**, between about 92.5% and 94.5% over the run.

### Run 4: a lower learning rate

Run 3 with the learning rate cut from 3e-4 to 1.5e-4, and nothing else. Val accuracy was smoother, but the run ended
worse: **93.74%**, val loss **0.2074**. It started slower (84.75% at step 500 against about 87.6%) and never caught up.
Train loss still fell to about 0.03, so a smaller learning rate did not fix the overfitting. Where runs 3 and 4
disagreed, 82 images favored run 3 and 64 favored run 4, which is borderline noise. The honest summary is that
lowering the learning rate didn't help.

**A mishap:** `train.py` starts training the moment it runs, and it was started by accident. Windows ignores case in
file names, so `run4_lower_LR.png` and `run4_lower_lr.png` are the same file, and the finished run 4 plot was
overwritten. We stopped it after about 2 minutes and rebuilt the plot by cropping a screenshot of the finished one,
so it is lower resolution than the others. That's why `train.py` now refuses to start if its output files already
exist. (All the EuroSAT plots also show an old "run 2 was 94.92%" reference line, because the titles are baked into
the PNGs.)

### Choosing the backbone (2026-12-18)

| Run | What changed | Val loss | Val acc |
|--:|---|--:|--:|
| 1 | Baseline, no dropout | ~0.21 | not measured |
| 2 | Dropout 0.1 (+ residual dropout) | 0.2099 | 94.92% |
| **3** | **+ random shift (4 px, mirrored)** | **0.1820** | **94.50%** |
| 4 | Run 3 with LR 1.5e-4 | 0.2074 | 93.74% |

We picked **run 3** (`eurosat_run3_shift_best.pt`) for the lowest val loss, and stopped tuning there. The remaining
differences were within the val noise, and the real goal was the Mars fine-tune. We kept the weights of run 3 only:
runs 2 and 4 were scored first and then deleted, with their plots kept.

**Not tried:** cosine learning-rate decay, a higher peak LR with warmup, mixup/CutMix, longer schedules. And since val
was used to choose among four runs, its numbers are slightly optimistic.

### The EuroSAT test (once, 2026-12-18)

With the backbone chosen, we scored run 3 on the test set, once (`python vit/evaluate.py <weights> --test`, no
augmentation). Loss here is per image. Perplexity is exp(loss), and 10.0 would be random guessing.

| Split | Images | Loss | Perplexity | Accuracy |
|---|--:|--:|--:|--:|
| train | 20,269 | 0.0793 | 1.083 | 97.27% |
| val | 2,380 | 0.1712 | 1.187 | 94.50% |
| **test** | 2,380 | 0.2122 | 1.236 | **93.99%** (2,237/2,380) |

Test is about 0.5 points below val. That's within the margin, and slightly lower is what you'd expect, because val
picked the checkpoint. The weakest test classes were Highway (89.0%) and PermanentCrop (89.5%). The 7.3% of images
we removed as possible overlaps are in no split, so this may be a little better than on the raw dataset.

**An independent check:** `scripts/model_testing/test.py` was written from scratch (build the model, load the state
dict, `.eval()`, sum the loss over the test set, divide by 2,380, `exp`). It gave test loss 0.2122 and perplexity
1.2364 on the same weights, matching `vit/evaluate.py`. That was a second scoring of the same model with nothing
tuned, so the test set is still untouched as far as model choices go. **It is spent now: don't use it to pick
anything else.**

---

## Part 2: fine-tuning on Mars

Mars is a harder, lopsided problem: 8 classes, and about 81% of the images are "Other". Train has 8,545 images, val
1,069 and test 1,062. The rare classes are tiny (val: Impact Ejecta 7, Dark Dune 15, Spider 13).

That changes how to judge it. Always guessing "Other" scores **80.82% accuracy** on val, so accuracy is nearly
useless here, and its macro-F1 is only **0.112**. We judge by macro-F1 and per-class recall. The loss is weighted by
class (N / (K x count), which makes a rare class count much more), and the best epoch is the one with the highest
val macro-F1.

### mars_ft_1: fine-tune the EuroSAT backbone

The recipe: load run 3 without its head, train only the new head for 10 epochs (LR 1e-3, the
backbone frozen), then unfreeze everything for 30 epochs at a low LR (5e-5).

What happened:
- The head-only stage plateaued at a macro-F1 of about 0.23.
- Unfreezing lifted it to 0.30-0.34. Val loss jumped right after unfreezing (1.57 to 1.89) and then recovered.
- The best epoch was 17: macro-F1 **0.336**, accuracy 45.93%. Averaged over epochs 16-40 it was **0.307** (+-0.019).
- Epoch to epoch it was noisy (0.26-0.34), because one image moves a tiny class by a lot. So "the best epoch" is
  optimistic, and we compare runs on a late-window average instead.
- Accuracy (46%) is far below always guessing "Other", because the class weights push the model to guess rare
  classes. "Other" recall is only 43%.

### mars_scratch_1: the control

The question was whether EuroSAT pretraining helped at all, so we trained the same model from random weights: one
stage, 100 epochs, LR 3e-4, the same class weights.

It climbed slowly. Epochs 16-40 averaged only 0.243, and it took about 60 epochs to get to where the fine-tune
started. So the fair comparison is each run's late window:

| | Best val macro-F1 (epoch) | Late-window mean | Val acc at best |
|---|--:|--:|--:|
| mars_ft_1 (pretrained) | 0.336 (17) | 0.307 +-0.019 (epochs 16-40) | 45.93% |
| mars_scratch_1 (random) | 0.345 (98) | 0.296 +-0.021 (epochs 61-100) | 52.57% |

The late windows differ by 0.011 against a spread of about 0.02, and the best epochs even point the other way.
**Both are within noise: on this data, EuroSAT pretraining did not measurably improve the final macro-F1.** What it
did was get there faster, in about 17 epochs instead of about 60.

We think it's because Mars is grayscale orbital photos at a very different scale from RGB satellite tiles, and the
rare val classes are tiny, but we didn't test either explanation.

The scratch run's best epoch is optimistic too: its last epoch (100) scored only 0.274, and its Impact Ejecta
recall was 0% at the best epoch and 4 out of 7 at epoch 100. Its val loss bottomed out at 1.18 and averaged about
1.36 late in the run, so it overfits as well.

Per-class recall at each run's best epoch:

| Class | mars_ft_1 | mars_scratch_1 |
|---|--:|--:|
| Other | 42.7% | 49.4% |
| Crater | 44.9% | 64.1% |
| Dark Dune | 53.3% | 80.0% |
| Slope Streak | 74.1% | 70.4% |
| Bright Dune | 77.8% | 80.6% |
| Impact Ejecta | 42.9% | 0.0% |
| Swiss Cheese | 82.8% | 72.4% |
| Spider | 30.8% | 30.8% |

### Deciding to stop (2026-12-20)

The runs were good enough for the writeup, so we stopped tuning Mars. We chose **`mars_ft_1`** for the test before
running it: it was tied with scratch on val, and it's the model that uses the pretrained backbone, which is what the
project set out to test.

### The Mars test (once, 2026-12-20)

One pass over the 1,062 test images (`scripts/model_testing/final_mars_test.py`), no augmentation, `.eval()`. We
first ran the script on val, where it reproduced the training log exactly (loss 1.5465, accuracy 45.93%, macro-F1
0.336), so we trusted its metrics. The 95% intervals come from resampling the test images 2,000 times.

| | Loss | Accuracy | Macro-F1 |
|---|--:|--:|--:|
| Always guessing "Other" | | 82.67% | 0.113 |
| val (best epoch, optimistic) | 1.5465 | 45.93% | 0.336 |
| val (mean over epochs 16-40) | | | 0.307 |
| **test** | **1.7531** | **39.55%** (95% CI 36.7-42.6) | **0.243** (95% CI 0.205-0.279) |

| Class | Test images | Recall | Precision |
|---|--:|--:|--:|
| Other | 878 | 37.0% | 95.0% |
| Crater | 79 | 53.2% | 21.0% |
| Dark Dune | 16 | 6.2% | 3.0% |
| Slope Streak | 25 | 48.0% | 13.5% |
| Bright Dune | 15 | 60.0% | 40.9% |
| Impact Ejecta | 8 | 37.5% | 4.8% |
| Swiss Cheese | 29 | 82.8% | 9.3% |
| Spider | 12 | 33.3% | 7.3% |

What it says:
- **Test is clearly below val, and most of the gap is the selection effect.** The val number was the best of 40
  epochs on tiny classes, so it was optimistic (the late-window mean was already 0.307). Test 0.243 is lower still,
  and its interval (0.205-0.279) doesn't reach 0.336. Part of the gap may be that test holds different photo sites
  (untested).
- **It is still about twice the always-"Other" macro-F1 (0.113),** but accuracy is far below it (39.6% against
  82.7%). The class weights trade accuracy for rare-class recall, and the cost shows up as precision: only 37% of
  "Other" images are recognized, and 213 of them were called Swiss Cheese (Swiss Cheese precision: 9.3%).
- **Dark Dune fell from 53% on val to 6% on test** (1 of 16). The classes are tiny (test: Dark Dune 16, Impact Ejecta
  8, Spider 12), so one image moves a class by 6-12 points. Read the per-class recall as rough.
- **Attention maps** (`plots/mars_final_attention.png`: the CLS token's attention in the last block, one image per
  class): the model often looks at the object, such as a crater rim, a dune body or the dark pit of an Impact Ejecta.
  On the Slope Streak image it looks hardest at the black no-data strip at the photo's edge, and the Spider image has
  one next to it too. That's one example each, not a finding, but it fits the possibility that the model uses the
  photo edge as a cue. We didn't test it.
- **The pretraining question, answered:** no measurable benefit on the final score (a tie on val), but faster to
  converge. Only the fine-tuned model was scored on test, so there is no scratch-against-fine-tune comparison on test.

**The Mars test set is spent. Don't use it to pick anything else.**

---

## What we'd take away

- **Loss and accuracy can tell different stories.** The shift cut EuroSAT val loss by 13% and left accuracy where it
  was. Decide which one you're optimizing before you pick the model.
- **With 2,380 val images, a difference under about a point is noise.** Three of our comparisons (run 2 against 3,
  3 against 4, and scratch against fine-tune) ended with "within noise" and we said so.
- **Numbers picked from many epochs are optimistic.** Mars val said 0.336, and test said 0.243.
- **On a lopsided dataset accuracy misleads.** Macro-F1 and per-class recall are the honest numbers, but with 8-16
  test images in a class they're rough.
- **Pretraining bought speed, not a better score,** when the new data was very different (RGB satellite tiles to
  grayscale Mars photos). We have untested guesses about why.

To add a run: change `RUN_NAME` in `vit/train.py` first (it refuses to overwrite), then add it to the story above.
