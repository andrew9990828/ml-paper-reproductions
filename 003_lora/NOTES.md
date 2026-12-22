# LoRA Notes

## What I Used to Think LoRA Was

- I thought the paper was saying most of a model's parameters are useless, and that rank was just the number of columns in a matrix. Both were wrong.
- The pretrained weights matter a lot. The claim is about the **update** fine-tuning would make, not the weights themselves.
- Rank is the number of linearly independent columns (the number of pivots after row reduction), not the number of columns.

## What LoRA Actually Is

- LoRA freezes the pretrained weights `W₀` and learns a small additive correction instead of editing them:

```text
h = W₀x + BAx
```

- `W₀` is full rank and untouched. The hypothesis is that the update `ΔW` needed to adapt to a task has a low intrinsic rank, so it can be written as `BA`.
- The expensive thing is full fine-tuning (a full copy of the model per task), not pre-training. LoRA is a cheap way to adapt a model that's already pretrained.
- `A` and `B` are new parameters. The "0.01%" in the abstract is how big that add-on is compared to the original model, not a slice of the original weights.
- It isn't re-weighting existing weights. Every weight in `W₀` is used at full strength, and the adapter adds its own small push to the layer's output.

## The Math

### Reading the equation from section 2

```text
max over Φ:   Σ over (x,y) in Z   Σ over t=1..|y|   log P_Φ( y_t | x, y_<t )
```

- Outer sum: every (question, answer) pair in the training set. Inner sum: every token position in the answer.
- `P_Φ( y_t | x, y_<t )` is the probability the model gives the correct next token, given the input and the tokens so far.
- It's my cross-entropy training loop with the sign flipped. Maximizing this is the same as minimizing my loss.
- LoRA keeps all of this and changes only what gets optimized: a small set of parameters `Θ` instead of all of `Φ`.

### Rank and the shapes

- Rank 1 example: a 3×3 matrix with columns that are multiples of each other has one pivot, so rank 1. It's a column times a row (3 + 3 = 6 numbers instead of 9).
- `B` is `[d, r]` and `A` is `[r, k]`, so `BA` is `[d, k]`, the same shape as `W₀`. That's what lets them be added.
- `B` starts at zeros and `A` is Gaussian, so `BA = 0` at the start and the model begins identical to the pretrained one.
- The update is scaled: `ΔWx` is multiplied by `α/r`, where `α` is a constant. The paper says that with Adam, tuning `α` is roughly the same as tuning the learning rate, so they "simply set α to the first r we try and do not tune it." The scaling means you don't have to retune the learning rate every time you change `r`.
- `BA` can have rank at most `r`. LoRA forces the update to be low rank. It doesn't find out that it is.

### Why it's small

```text
full update:    d × k
LoRA:           r(d + k)
```

- My GPT, one 384×384 matrix at `r = 8`: 147,456 vs 8 × (384 + 384) = 6,144, about 24× smaller.
- Three things make it small: a tiny `r`, only a few matrices get adapters, and `W₀` adds nothing to the trainable count.

## Why It's Cheaper

- `W₀x` is still computed on every forward pass. The savings are not from skipping it.
- The savings are in the training state. Each trainable parameter needs its weight, its gradient, and two Adam values (about 4× its size). LoRA only keeps the gradient and Adam state for `A` and `B`.
- Backprop still flows through the frozen layers (earlier layers need the error), but it skips the weight gradient for `W₀`. That's about a third of the compute and roughly the 25% speedup the paper mentions.
- It's the same idea as `no_grad()` (skip the bookkeeping), but not as cheap as inference, because activations are still stored.
- Frozen in PyTorch is `requires_grad = False`.
- The attention bottleneck (quadratic in sequence length) is a different cost and LoRA doesn't help with it.
- After training, `W = W₀ + BA` merges into the original weights. No extra inference latency, and swapping tasks is just subtracting one `BA` and adding another.

## Section 3: Why Not the Alternatives?

| Method | Problem |
| --- | --- |
| Adapters | Extra layers inside the block, processed sequentially, so inference latency (worst at small batch sizes) |
| Prefix tuning | Hard to optimize (performance isn't monotonic in parameters) and it uses up part of the context window |
| LoRA | Neither, since it merges into the weights and doesn't touch the sequence |

## Experiments (Sections 5 and 7)

- Section 5.5 (Table 4, GPT-3 175B): the paper says "LoRA matches or exceeds the fine-tuning baseline on all three datasets."

| Method | Trainable params | WikiSQL | MNLI-m |
| --- | --- | --- | --- |
| Full fine-tuning | 175,255.8M | 73.8 | 89.5 |
| BitFit | 14.2M | 71.3 | 91.0 |
| Adapter (H) | 7.1M / 40.1M | 71.9 / 73.2 | 89.8 / 91.5 |
| LoRA | 4.7M | 73.4 | 91.7 |
| LoRA | 37.7M | 74.0 | 91.6 |

  - At 4.7M, LoRA is a hair below full fine-tuning on WikiSQL (73.4 vs 73.8, and the noise is about ±0.5), and clearly above on MNLI (91.7 vs 89.5). "Matches or exceeds" is accurate, but it doesn't win everywhere.
  - 4.7M params is `r=1` on `Wq` and `Wv` (or `r=2` on `Wv` alone, per the appendix), and 37.7M is `r=8` on `Wq` and `Wv`. That's about 37,000× and 4,600× fewer than 175B.
  - BitFit (biases only) is 14.2M and still a bit worse on WikiSQL, so fewer parameters doesn't automatically mean worse. LoRA gets better accuracy per parameter.
- Section 4.2 efficiency claims: VRAM during training on GPT-3 175B goes from 1.2TB to 350GB, checkpoint size from 350GB to 35MB (`r=4`, `Wq` and `Wv`), and training is about 25% faster (32.5 → 43.1 tokens/s per V100).
- 7.1 (Table 5, fixed budget of 18M params on GPT-3):

| Adapted | `Wq` | `Wk` | `Wv` | `Wo` | `Wq,Wk` | `Wq,Wv` | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r | 8 | 8 | 8 | 8 | 4 | 4 | 2 |
| WikiSQL (±0.5) | 70.4 | 70.0 | 73.0 | 73.2 | 71.4 | 73.7 | 73.7 |
| MNLI (±0.1) | 91.0 | 90.8 | 91.0 | 91.3 | 91.3 | 91.3 | 91.7 |

  - `Wq` or `Wk` alone are clearly worse. `Wv` alone or `Wo` alone are close to the best (within about 0.5-0.7 on WikiSQL). The paper says adapting `Wq` and `Wv` together gives the best result overall.
- 7.2 (Table 6, rank sweep): for `Wq` + `Wv`, `r=1` gets 73.4 on WikiSQL and `r=8` gets 73.8, and `r=64` (73.5) is no better. `Wq` alone needs a larger `r`. The paper also says they don't expect a small `r` to work on every task. A task in a different language than pre-training might need a much bigger `r`.
- 7.2 (Figure 3): they compare the `A` matrices from `r=8` and `r=64` runs (layer 48 of 96). The top singular direction overlaps a lot (similarity > 0.5) and the others don't. That's their explanation for why `r=1` works. Figure 4 repeats it across two random seeds, with two random Gaussian matrices as the "no overlap" control.
- SVD splits a matrix into rank-1 pieces ordered by importance. Keeping the top `r` gives the best rank-`r` approximation. The singular values tell you the effective rank.

## Be Skeptical About

- It's the authors' own comparison, often against baseline numbers from other papers.
- Beating full fine-tuning might mean full fine-tuning overfit or was under-tuned, not that low rank is better.
- `ΔW` is probably only approximately low rank.
- GPT-3 results might not look the same on a small model like mine.

## Questions I Still Have

- The heatmaps in 7.2 (I get the conclusion, not the details of how the similarity is computed).
- Why `Wq` and `Wv` specifically? The paper seems to find it empirically.
- Why does `α/r` keep the learning rate roughly stable across ranks? (They state it but I haven't worked out the reason.)

## What I Want to Test on My GPT

- Fully fine-tune the GPT, take the SVD of `ΔW`, and see whether the singular values drop off fast.
- Sweep `r` (1, 4, 8, 16) and plot validation loss against trainable parameter count.
- At a fixed budget, compare adapting `Wq` only, `Wq` + `Wv`, and all four.
- Compare LoRA vs full fine-tuning on memory and loss.

## Big Lessons

> Don't stare at an ML equation like it's alien language. Read it out loud, peel off the outer layer, and write it as a loop.

- A lot of what the paper uses is linear algebra I just learned (pivots, rank, SVD).
- The code is small. The LoRA layer is about 20 lines, and the real work is the experiments.
