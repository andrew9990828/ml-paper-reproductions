# Build your own Vision Transformer

Write a small ViT yourself, one piece at a time, and teach it to classify satellite images. You get the skeleton, a
check for every piece that tells you what's wrong, and hints. It's the same model this repo trains
(2,721,226 parameters), so when you finish you can compare it with the finished one in [`../vit/`](../vit/).

![ViT architecture, read from bottom to top](../docs/vit_architecture.svg)

**You need:** basic PyTorch (tensors, `nn.Module`) and the Setup steps in the [main README](../README.md#setup).
Part 1 needs no data and no GPU. Part 2 trains on EuroSAT (see [Data](../README.md#data-not-included)), and a GPU
makes it much faster (about 25 seconds on an RTX 2070).

## What's in here

```
build-your-own-vit/
  README.md      this file
  your-vit/      everything you work in
    attention.py   TODO 1-3
    model.py       TODO 4-7
    train.py       TODO 8-10
    HINTS.md       hints for every TODO
```

## How it works

Each file has `TODO`s with the steps spelled out in the comments. Run the file from the project root:

```powershell
python build-your-own-vit/your-vit/attention.py     # checks TODO 1-3
python build-your-own-vit/your-vit/model.py         # checks TODO 4-7
python build-your-own-vit/your-vit/train.py         # checks TODO 8-10, then trains
```

It runs the checks in order and stops at the first one that isn't passing:

```
[ ok ] 1. split heads
[todo] 2. attention weights  <- you are here (TODO 2: write attention_weights)
```

`[todo]` means you haven't written it yet. `[fail]` means you did, and the message says what's wrong. Fix it, run again.
Your code never has to be the same as the reference: it just has to pass.

## The path

| Step | File | You write | The idea |
|---|---|---|---|
| 1 | `attention.py` | `split_heads` | cut each token into one slice per head |
| 2 | `attention.py` | `attention_weights` | how much should each token listen to each other token? |
| 3 | `attention.py` | the rest of `forward` | take the weighted average, glue the heads back |
| 4 | `model.py` | `PatchEmbedding` | turn the image into a list of tokens |
| 5 | `model.py` | `Embeddings` | add the CLS token and the positions |
| 6 | `model.py` | `Block` | attention + MLP, each with a skip connection |
| 7 | `model.py` | `ViT.forward` | stack it all and read the CLS token |
| 8 | `train.py` | `make_loss_and_optimizer` | what to shrink, and who changes the weights |
| 9 | `train.py` | `train_step` | forward, backward, update |
| 10 | `train.py` | `evaluate` | score the model fairly, on images it didn't train on |

Do them in order. Steps 4 and 5 don't need attention, so you can also do them first.

## Stuck?

[HINTS.md](your-vit/HINTS.md) has three layers for each TODO: the idea, a toy example on a different tensor, and the most
common bug. Open them one at a time. The finished versions are in [`../vit/`](../vit/): `attention.py`, `model.py`
and `train.py` (a full 100-epoch version of Part 2).

## What done looks like

```
[ ok ] 10. evaluation

Training on cuda. Before training: val loss 2.384, accuracy 8.1%  (guessing: 2.30, 10%)
...
After 300 steps: val loss 0.575, accuracy 79.7%
```

Your numbers will differ a little (random starts), but 300 steps should land well above 40%. A full run with
dropout and random-shift augmentation reaches about 94.5% on validation. [RUNS.md](../RUNS.md) is the log of how
this repo got there.

## Where to go next

- Add `nn.Dropout` to the model, then a random shift to the images, and compare the validation loss (that's what
  runs 2 and 3 in [RUNS.md](../RUNS.md) did).
- Draw what the CLS token looks at: `MultiHeadAttention.last_weights` keeps the attention weights from the last
  forward pass. [`../scripts/model_testing/final_mars_test.py`](../scripts/model_testing/final_mars_test.py) shows how.
- Pretrain on EuroSAT, then fine-tune on a different dataset ([`../scripts/model_testing/finetune.py`](../scripts/model_testing/finetune.py)),
  and compare with training from scratch. That's the question the rest of this repo asks.
