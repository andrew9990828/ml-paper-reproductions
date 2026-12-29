# ML Paper Reproductions

I've found that I understand a lot of ML papers pretty well right up until I open a blank Python file.

So I take the core idea from a paper, rebuild as much of it as I can from scratch in PyTorch, and test it on a smaller scale. This is where I keep the code, the experiments, and the notes I wish I'd had when I started.

**Want to build one yourself?** Start with the [CNN](002_lenet_inspired_cnn/skeleton/) if you're new to PyTorch, or jump into the [Vision Transformer](004_vit/build-your-own-vit/) if you're curious about attention. You can build and check the entire ViT model on a CPU before downloading a single image.

![Eight landmarks on Mars, each paired with a heatmap showing which image patches received the most attention](004_vit/plots/mars_final_attention.png)

*My ViT on [Mars landmarks](004_vit/docs/citation.md), one correct prediction per class. Brighter patches got more attention from the classification token in the last block. The crater rim in the second image makes sense to me. I'm still curious about the black border in the fourth.*

## Pick a project

| Project | What I built and tested | Start here |
| --- | --- | --- |
| [000 · GPT](000_base_gpt/) | Trained a 47.7M-parameter GPT on 100,000 stories from TinyStories. Test perplexity was **5.20** on 1,000 held-out stories. | [GPT starter](000_base_gpt/skeleton/) |
| [001 · RAG-Sequence](001_rag/) | Used DPR and BART to answer 50 baseball questions. Tried four chunk sizes and tracked where the pipeline lost good answers. | [RAG starter](001_rag/rag_skeleton/) |
| [002 · LeNet-inspired CNN](002_lenet_inspired_cnn/) | Classified handwritten digits with 20,490 parameters and **98.80% test accuracy** on MNIST. | [CNN starter](002_lenet_inspired_cnn/skeleton/) |
| [003 · LoRA](003_lora/) | **In progress.** With rank-8 adapters on my GPT's query and value projections, **0.41%** of the parameters are trainable. I still need to run the LoRA and full fine-tuning experiments. | [Layer](003_lora/lora/lora_layer.py) · [Notes](003_lora/NOTES.md) |
| [004 · Vision Transformer](004_vit/) | Built a 2.7M-parameter ViT, reached **93.99% test accuracy** on my [cleaned EuroSAT split](004_vit/data/data_splits.md), then fine-tuned it on Mars. | [ViT starter](004_vit/build-your-own-vit/) |

## Try it without training anything

With Python 3.10+ and PyTorch installed, run either command from the repo root. Both work on a CPU.

```bash
# Score the included CNN weights on MNIST. Expect 98.80% test accuracy.
python 002_lenet_inspired_cnn/cnn/evaluate.py final_run

# Run seven checks on the ViT, from splitting attention heads to backpropagation.
python 004_vit/scripts/setup/check_model.py
```

The CNN weights, MNIST test set, and [RAG results](001_rag/data/eval/) are included. The GPT and ViT checkpoints are excluded from Git. LoRA uses the trained GPT.

## Build it yourself

Each starter leaves the core implementation up to you. The finished version lives alongside it so you can compare approaches.

- **Follow a digit through the CNN.** Open the [interactive walkthrough](002_lenet_inspired_cnn/cnn-forward-pass.html) locally in your browser. It uses example weights so you can follow the arithmetic from pixels to ten scores.
- **Split attention into three heads.** The [first ViT exercise](004_vit/build-your-own-vit/your-vit/attention.py) takes you from `[2, 65, 192]` to `[2, 3, 65, 64]`. The check catches a particularly annoying bug where the shape is right but the values are in the wrong order. There are [hints](004_vit/build-your-own-vit/your-vit/HINTS.md) if you get stuck.
- **Compare two kinds of attention.** Find the line in [GPT](000_base_gpt/gpt/attention.py) that keeps a token from seeing the future. Why can the [ViT](004_vit/vit/attention.py) leave it out?

## Two things I learned

### Does knowing what Earth looks like help on Mars?

The pretrained ViT got a head start. A second ViT trained from scratch on Mars eventually caught up. Late in training, their average validation macro-F1 scores were **0.307** and **0.296**, close enough that I couldn't tell if pretraining helped the final score. I only evaluated the fine-tuned model on the Mars test set.

Why macro-F1? Guessing “Other” for every Mars test image gets **82.7% accuracy** without ever identifying a single crater. Macro-F1 gives each class equal weight.

[Training runs](004_vit/RUNS.md) · [Test results by class](004_vit/plots/mars_final_test.png) · [What I learned building the ViT](004_vit/NOTES.md)

### What if the RAG pipeline already generated a better answer?

For each question, I generated one answer per retrieved passage and asked the scorer to pick from ten candidates. With 100-token chunks, the selected answers averaged **0.158 token F1**. If I used the reference answers to pick the best candidate each time, that went up to **0.338**.

The scorer doesn't get to see the reference answers. That gap tells me how much room there is to improve selection while keeping the retriever and generator exactly as they are.

[Experiment report](001_rag/report.md) · [Selected vs. best available answers](001_rag/data/eval/plots/selected_vs_oracle_f1.png) · [Scoring code](001_rag/src/generator.py)
