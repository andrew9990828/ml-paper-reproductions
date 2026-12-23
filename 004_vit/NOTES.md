# What I learned building a Vision Transformer

The goal of this project was to take what I learned building an LLM and a CNN from scratch and apply it to a small
vision transformer (ViT), built from scratch in PyTorch. I wanted to understand what was similar, what was different,
and why.

## 1. ViT vs. a CNN

**What a CNN assumes.** Locality. As a kernel slides across the image, each output only sees a small neighborhood of
pixels, and every position is computed with the same kernel weights. So "a shifted picture is the same picture" is
built into a CNN.

**What the ViT does instead.** A ViT has to learn those relations from scratch:

- **The patch embedding is itself a convolution** (kernel 8, stride 8), so it jumps one whole patch at a time. A 64x64
  image becomes 64 patches (an 8x8 grid of 8x8-pixel patches), and each patch turns into one 192-number token.
- **After that there are no more convolutions.** Attention lets every token look at every other token from the very
  first block, while a CNN's view only grows layer by layer.
- **Positions are learned**, so there's no locality at the start. The ViT has to work out where each patch is relative
  to every other patch.
- **The CLS token** is a blank token in front of the patches. By the end it has collected a summary of the image, and
  the classifier reads only that token.

**Evidence that this costs something.** In run 2, moving the val images by just 6 pixels changed **4.0%** of the
predictions. My flips and rotations never move pixels relative to the patch grid, so the model had never seen a
shifted image. Adding a random 4 px shift in run 3 cut the val loss from **0.2099 to 0.1820** (13% lower), while
accuracy stayed within noise (94.92% to 94.50%, where the margin is about +-0.9 points).
(Sources: `RUNS.md`, runs 2 and 3; `plots/run3_shift.png`; the conv is `PatchEmbedding` in `vit/model.py`.)

A ViT also looks much more like a GPT than like a CNN, which is the next section.

## 2. ViT vs. a GPT

The biggest differences are how the embeddings are prepared, how attention works, and how the model makes its guess.
The blocks in between are the same.

| | My GPT | This ViT |
|---|---|---|
| Input | token IDs, looked up in an embedding table | image patches, through a conv (kernel 8, stride 8) |
| Before the blocks | token embeddings + position embeddings | CLS token in front of the patch tokens, + position embeddings |
| Block | pre-norm, attention + MLP, two skip connections | the same |
| Size | 16 blocks, width 384, 6 heads | 6 blocks, width 192, 3 heads |
| Attention | causal mask: a token only sees earlier tokens | no mask: every token sees every token |
| Output | next-token scores at every position (50,257 logits) | class scores from the CLS token only (`[B, 10]` on EuroSAT, `[B, 8]` on Mars) |
| Softmax | in the loss, not the model | the same |

- **Why we need a CLS token:** the classifier needs one vector that summarizes the whole image, so a blank token
  goes in front of the patches and collects that summary as it passes through the blocks.
- **Why there's no causal mask:** I want each patch to be able to look at every other patch and build those
  relationships. The attention process itself is exactly the same as in the GPT.
- **How it guesses:** instead of scores for every word in the vocabulary, the transformer's output goes through a
  classification head that takes the CLS token (token 0, after the final LayerNorm) and gives `[B, #classes]`. These
  are raw scores (logits). The loss applies the softmax, and the guess is the highest score.

**Evidence:**
- The block is the standard one. Before I added dropout, my model matched torchvision's `VisionTransformer` to
  **6.6e-7** with the same weights.
- There's really no mask: the attention checks in `scripts/setup/check_model.py` compare against
  PyTorch's `scaled_dot_product_attention` with no mask.
- Size: **2,721,226 parameters** (with 10 classes) and 65 tokens per image (1 CLS + 64 patches).
- Perplexity is just exp(loss): the effective number of classes the model is torn between. EuroSAT test perplexity
  was **1.236** (random guessing on 10 classes would be 10.0).

## 3. How I split the data

Splitting the data was arguably the most annoying part of this process. When I looked at the EuroSAT split, I realized
that some images looked nearly identical: pictures of the water in the SeaLake class looked literally the same across
train, val and test. I wanted to be sure there was no leakage, and for a dataset like this that's almost impossible to
guarantee.

**The rule: no train image in val or test.** Here's how I tried to hold it:

1. **Find overlapping images.** Some EuroSAT images show the same ground shifted a few pixels, under different file
   names. 81 such groups crossed my first random split. I listed overlapping images as groups (242 groups, 499
   images) in `scripts/data_handling/eurosat/overlap_groups.txt`, and the split keeps each group together in one set.
   (That file lists groups to keep together. It isn't a list of images to throw away.)
2. **Check the split.** I had Claude write `scripts/setup/compare_splits.py`. It compares val with train, test with
   train, and val with test, using two tests: a shift test (the fine detail matches at some shift) and a pixel test
   (the pixels are nearly identical, which catches flat images like open water).
3. **Remove what's still unsure.** Both images of every suspicious pair are removed from the sets, and logged in
   `removed.csv` next to them.

I repeated this for the Mars set. Its published split leaks (12 overlapping photo pairs cross it), so I made my own
split by **site**: photos of the same or neighboring ground (footprints within 10 km) form 11 site groups, and a site
always stays in one set.

| | EuroSAT (pretraining) | Mars (fine-tuning) |
|---|--:|--:|
| Original images | 27,000 | 10,815 |
| Removed as unsure | 1,971 (7.30%) | 139 (1.29%) |
| Train / val / test | 20,269 / 2,380 / 2,380 | 8,545 / 1,069 / 1,062 |
| Hit hardest | SeaLake 33.37% removed, AnnualCrop 18.23% | Swiss Cheese 3.36% (10 images) |

Sites can't be cut, so Mars is only near 80/10/10 per label (Bright Dune is 79.5 / 14.5 / 6.0).

**Evidence that it held** (full tables in `data/data_splits.md`):
- Shared files across train/val/test pairs: **0** in both datasets. Shared identical images: **0**.
- Unsure pairs found by `compare_splits.py --check`: **0** for every set pair in both datasets.
- Known same-ground pairs crossing sets: **0** of 260 (EuroSAT overlapping images) and **0** of 57 (Mars photos
  within 10 km).

**What I can and can't claim.** I can say "no *detectable* overlap", not "no leakage". EuroSAT's RGB files have no
coordinates, so neighboring ground that doesn't overlap can't be detected. A control test showed borderline matches
happen about as often by chance, so many of the removed images were probably harmless. That means my EuroSAT numbers
are "on the cleaned split" and may be a little easier than on the raw data. The cleaning removed possible overlaps,
not bad images, and I never screened the labels.

## 4. What I tried

The ground rules, so the results mean something: **one change per run**, **choose models on val**, and **score each
test set once**, only after the model was chosen.

| Stage | What I did | Result |
|---|---|---|
| EuroSAT, runs 1-4 | one change each: dropout, random shift, a lower learning rate | run 3 had the best val loss (0.1820), so it became the backbone |
| EuroSAT test | scored run 3 once | **93.99%** (val was 94.50%) |
| Mars fine-tune | the EuroSAT backbone, head first and then unfrozen | best val macro-F1 0.336, late-window mean 0.307 |
| Mars control | the same model from random weights | best 0.345, late-window mean 0.296: a tie |
| Mars test | scored the fine-tuned model once | macro-F1 **0.243** |

- **Noise matters.** With 2,380 val images, EuroSAT accuracy is only good to about +-0.9 points, so most of the
  differences I saw were within it. (The run-by-run details are in section 5 and in `RUNS.md`.)
- **A mishap:** `train.py` starts training the moment it runs, and it was started by accident once. Windows ignores
  case in file names, so it overwrote a finished plot. Now it refuses to start if its output files already exist.

## 5. How I fought overfitting

I forgot to turn on dropout in my first run. That turned out to be useful, because I saw the overfitting right away:
the val loss was about 0.21, and the training loss was well below it (from memory, by at least ~0.15. I didn't keep
that run's plot, so treat both numbers as rough). From there I changed one thing per run:

| Run | What I changed | Val loss | Val acc | Train acc |
|--:|---|--:|--:|--:|
| 1 | nothing (no dropout) | ~0.21 | not measured | not measured |
| 2 | dropout 0.1 (+ dropout on attention's output) | 0.2099 | 94.92% | 99.0% |
| 3 | + random shift of up to 4 px | **0.1820** | 94.50% | 97.3% |
| 4 | run 3 with a lower learning rate (1.5e-4) | 0.2074 | 93.74% | not measured |

- **Run 2, dropout:** the val loss was nearly the same as run 1 (0.2099), and the model still hit 99.0% on train
  against 94.9% on val. Digging into the mistakes showed why it hadn't helped much: 55 val images were wrong at over
  90% confidence, and together they made up **58.8%** of the val loss. When I moved the val images by just 6 pixels,
  **4.0%** of the predictions changed. My flips and rotations never moved the image relative to the patch grid, so
  the model had never seen a shifted picture. That made me realize we needed a different approach.
- **Run 3, random shift:** during training, each image is shifted by up to 4 pixels (the edges are mirrored). This cut
  the val loss by **13%** and reduced memorization (train accuracy 99.0% to 97.3%). The accuracy change (94.92% to
  94.50%) is within the noise of about +-0.9 points on 2,380 val images. The overfitting was still there: train loss
  ended near 0.05 against about 0.2 on val.
- **Run 4, lower learning rate:** the val accuracy curve was smoother, but the run ended worse, and the train loss
  still fell to about 0.03. A smaller learning rate did not fix overfitting.

**One more guard:** I saved the checkpoint with the lowest *val loss*, not the highest accuracy. In run 3 the
accuracy peaked around 95.2% at step 6,500, but that wasn't the saved step.

**It showed up again on Mars:** during fine-tuning, the train loss kept falling (to 0.475 by epoch 40) while the val
loss stayed flat (mean 1.46 over epochs 20-40, range 1.34-1.62). The two losses aren't measured the same way (the
train loss is class-weighted and the val loss is plain), so the exact gap means little. The shape is what matters.

**What worked, honestly:** only the random shift clearly improved the val loss, and nothing closed the train/val gap.
I can't say whether dropout helped, because run 1's numbers were read off a plot and I never measured its accuracy.
To settle it I'd rerun the no-dropout baseline with the same logging.

**What I didn't try:** cosine learning-rate decay, a higher peak learning rate with warmup, mixup/CutMix, longer
schedules and more data. Weight decay stayed at AdamW's default (0.01).
(Sources: `RUNS.md`, runs 1-4 and the Mars notes; `plots/run2_dropout.png`, `plots/run3_shift.png`,
`plots/run4_lower_lr.png`.)

## 6. How fine-tuning went

This was my first time fine-tuning anything (I never fine-tuned my GPT), so it was a learning part of the project.
The idea is to keep what the model already learned in pretraining, swap in a new head that fits the new task, and use
a small learning rate so the pretrained weights don't get wiped out.

1. **Load the EuroSAT backbone without its head.** The old head had 10 outputs and Mars has 8, so only `head.weight`
   and `head.bias` are new (the script asserts exactly that).
2. **Train only the new head for 10 epochs** (LR 1e-3, backbone frozen). A frozen backbone also has to be in eval
   mode: `requires_grad=False` stops the weights from learning, but it doesn't turn dropout off.
3. **Unfreeze everything for 30 epochs** at a low learning rate (5e-5).

**Accuracy is the wrong yardstick here.** Mars is about 81% "Other", so always guessing "Other" scores **80.82%**
accuracy on val and a macro-F1 of only **0.112**. I judged by macro-F1 and per-class recall, with a class-weighted
loss, and picked each run's best epoch by val macro-F1.

**What happened:**
- The head-only stage plateaued at a macro-F1 of about **0.23**. Unfreezing lifted it to **0.30-0.34**. Val loss
  jumped right after unfreezing (1.57 to 1.89) and then recovered.
- **The control.** To see whether the pretraining mattered, I trained the same model from random weights:

| | Best val macro-F1 | Late-window mean | Epochs to get there |
|---|--:|--:|--:|
| Fine-tuned (EuroSAT backbone) | 0.336 | 0.307 +-0.019 | about 17 |
| From scratch (random weights) | 0.345 | 0.296 +-0.021 | about 60 |

The gap in the late-window means (0.011) is smaller than the spread (about 0.02), so **it's a tie**. Pretraining
didn't improve the final score. It only got there about 3.5x faster.

**The test result (scored once):** macro-F1 **0.243** (95% CI 0.205-0.279) and accuracy 39.6%, against **0.336** on
val. The val number was the best of 40 epochs on tiny classes, so it was optimistic.

| | Accuracy | Macro-F1 |
|---|--:|--:|
| Always guessing "Other" | 82.67% | 0.113 |
| My fine-tuned model, test | 39.55% | 0.243 |

- **It beats guessing on macro-F1 (about 2x), and loses badly on accuracy.** The class weights push the model to
  guess rare classes. Only 37.0% of "Other" images are recognized, and 213 of them were called Swiss Cheese (Swiss
  Cheese precision is 9.3%).
- **The rare classes are tiny**, so per-class recall is rough: Dark Dune fell from 53.3% on val to 6.2% on test, but
  that's 1 image out of 16 (test: Impact Ejecta 8, Spider 12).
- **Attention maps** (`plots/mars_final_attention.png`) show the model often looks at the object, like a crater rim
  or a dune body. On the Slope Streak image, though, it looks hardest at the black no-data strip along the photo's
  edge, and the Spider image has one nearby too. That's one example each, not a finding.

**Was it worth it?** For the final score, no. For speed, yes. A likely reason is that EuroSAT is RGB satellite tiles
and Mars is grayscale orbital photos at a very different scale, but I didn't test that.
(Sources: `RUNS.md` Part 2; `plots/mars_ft_1.png`, `plots/mars_scratch_1.png`, `plots/mars_final_test.png`.)

## 7. What I'd do next time

These are the four changes I'd make first, each tied to something I measured:

1. **Use gentler class weights.** My weights (N / (K x count)) gave "Other" a weight of 0.15 and Impact Ejecta 18.42,
   about **120x** more. The cost was a test accuracy of 39.6% against 82.7% for always guessing "Other", and
   precision on the rare classes between 3.0% and 40.9%. I'd try the square root of that ratio, which pushes less
   hard, and see whether the macro-F1 holds while the accuracy comes back.
2. **Make the numbers trustworthy.** Val had only 7 Impact Ejecta images and 13 Spider. The best epoch said 0.336 and
   the test said 0.243, and two runs I called a tie were separated by 0.011 against a spread of 0.02. I'd run each
   setting with a few seeds and use cross-validation by site, so I can see the noise instead of guessing at it. I'd
   also rerun the no-dropout baseline with full logging, to settle whether dropout helped (section 5).
3. **Test the photo-edge idea.** The attention maps hinted that the model watches the black no-data strips at the
   edge of the photos. I'd mask or crop those strips and see whether the score changes. If it does, the model has
   been using the edges as a cue.
4. **Pretrain on something closer to Mars,** or something much larger, to test whether the domain gap is the reason
   pretraining didn't help. That was my best guess, and I never tested it.

**Also on my list:** a learning-rate schedule (cosine decay with warmup), since a constant 3e-4 made val accuracy
zigzag between about 92.5% and 94.5%, and mixup/CutMix, since nothing I tried closed the train/val gap.
