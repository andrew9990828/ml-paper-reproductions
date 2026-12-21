# Build your own CNN

This is the blank version of Andrew's CNN. The files, names, and mental model
match the finished project; you fill in the actual implementation. Search for
`TODO` and delete each `raise NotImplementedError` when that section is done.

## What each file does

| File | What you're building |
| --- | --- |
| `scripts/prep_data.py` | Split MNIST into training, validation, and test files. |
| `cnn/model.py` | Put two convolution blocks and a linear layer together. |
| `cnn/train.py` | Make predictions, measure the error, update the weights, and save the best checkpoint. |
| `cnn/evaluate.py` | Score the chosen checkpoint on the test set, once. |

Build them in that order. Training uses validation to guide your choices;
save the test set for evaluating the checkpoint you finally choose.

The plotting code in `train.py` (`update_plot`) is given to you. Drawing the
chart isn't the point of the exercise.

## Start small

Use Python 3.10+ and a virtual environment with PyTorch, torchvision, and
matplotlib. Install a PyTorch build appropriate for your CPU or GPU.

This folder is self-contained, with its own data, weights, and plots. From
inside `skeleton/`, run scripts like this after filling them in:

```bash
python scripts/prep_data.py
python cnn/model.py
python cnn/train.py
python cnn/evaluate.py my_first_run
```

Run `cnn/model.py` before you train anything. It prints the output shape and
the parameter count, so you can catch a shape mistake in seconds.

Set `EPOCHS = 1` for your first run. Get a single batch working first, then
check that training can drive the loss down on that same batch. Scale up later.

## Check your work

You've got it right when:

- `cnn/model.py` prints `torch.Size([2, 10])` and `20490`.
- `prep_data.py` reports 54,000 training, 6,000 validation, and 10,000 test images.
- One epoch gets validation accuracy up around 95%.
- Ten epochs reach about 98.5% validation accuracy. Andrew's run scored
  **98.80% on the test set**.

Your numbers won't match exactly. The split and the weights start from
different random numbers.

## Keep these straight

- **Shapes:** `B` = batch size. Images are `[B, 1, 28, 28]`; scores are `[B, 10]`.
- **Pixels:** saved as 0-255 integers. Divide by 255 and add the channel dimension before the model sees them.
- **Loss:** cross-entropy takes raw scores, not probabilities. Don't softmax first.
- **Device:** move the batches AND the model to the GPU, or you get a "FloatTensor vs cuda.FloatTensor" error.
- **Accuracy:** divide by the number of images, not the number of batches.
- **Evaluation:** `eval()` is for layers that behave differently at test time; `no_grad()` stops gradient tracking. Use both.
- **Checkpoint:** save the weights whenever validation loss improves, not just at the end.
- **Test set:** look at it once. If you change the model after seeing it, it stops being a test.

No data, weights, or plots are included; `prep_data.py` downloads MNIST for you.

Learning scaffold based on Andrew Bieber's CNN project. Scaffold and TODOs
prepared with Claude; the core implementation is left for the learner.
