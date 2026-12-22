# LoRA From Scratch

Paper: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/pdf/2106.09685)  
Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang & Chen, 2021

## Goal

Implement LoRA (Low-Rank Adaptation) manually on top of my own GPT, then compare parameter-efficient fine-tuning against standard full fine-tuning.

The base model is [Andrew's GPT](../000_base_gpt/), built and trained from scratch in this repo. This project does not use a pretrained transformer or a high-level fine-tuning library such as `peft`.

The goals are to understand:

- what LoRA changes inside a transformer
- why low-rank adaptation drastically reduces the number of trainable parameters
- how freezing the base model changes training behavior and memory use
- how LoRA compares to full fine-tuning in loss and generated output

---

## Base Model

The base GPT lives in [`000_base_gpt/`](../000_base_gpt/). See its README for the full details. Summary:

| Property | Value |
| --- | --- |
| Tokenizer | GPT-2 (`tiktoken`) |
| Transformer blocks | 16 |
| Attention heads | 6 |
| Embedding width | 384 |
| Context length | 256 tokens |
| Output head | Weight-tied with the token embedding |
| Training data | 100,000 TinyStories stories |
| Test loss / perplexity | 1.6478 / 5.1957 |

The trained checkpoint (`pretrained-final.pt`) is excluded from Git, as are the data splits.

---

## Project Plan

1. Study the LoRA paper.
2. Load the trained base GPT.
3. Freeze all of the base model's parameters.
4. Implement a LoRA linear layer manually.
5. Attach adapters to selected transformer projections (for example the attention query and value projections, as in the paper).
6. Verify that only the adapter parameters are trainable, and count them.
7. Fine-tune on a smaller or specialized dataset (to be decided).
8. Run the same fine-tuning with all weights trainable, as the baseline.
9. Compare the two runs.

The comparison will include:

- trainable parameter count
- memory usage
- training behavior and loss curves
- generated output
- model behavior after fine-tuning

---

## LoRA

A transformer contains large trainable weight matrices. For a weight matrix `W`, standard fine-tuning updates the entire matrix.

LoRA freezes `W` and learns a low-rank update instead:

```text
W' = W + (alpha / r) * BA
```

where:

```text
A ∈ R^(r × d_in)
B ∈ R^(d_out × r)
r << d_in, d_out
```

`A` is initialized randomly and `B` is initialized to zero, so the adapted model starts out identical to the base model. Only `A` and `B` are trained, which is a small fraction of the parameters in `W`.

For this model, a 384 × 384 projection has 147,456 weights. A rank-8 adapter on it has 8 × 384 + 384 × 8 = 6,144 trainable parameters.

---

## Dataset

The base model was trained on TinyStories. The fine-tuning dataset for this project has not been chosen yet.

---

## Status

### Base GPT (done, in `000_base_gpt/`)

- [x] Build GPT from scratch
- [x] Train on TinyStories
- [x] Evaluate loss and perplexity on held-out stories
- [x] Generate text

### LoRA

- [x] Study LoRA paper
- [ ] Choose a fine-tuning dataset
- [ ] Implement low-rank adapter layer
- [ ] Freeze base GPT
- [ ] Insert LoRA adapters
- [ ] Verify trainable parameter count
- [ ] Fine-tune using LoRA
- [ ] Fine-tune the full model as a baseline
- [ ] Compare the two
- [ ] Record results
