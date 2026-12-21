# CNN Notes

## What I Used to Think a CNN Was

- I used to think a CNN was just a model that magically predicted a label for an image. That's partially right, but I had no clue how it actually worked.

## What a CNN Actually Is

- A CNN is a neural network that learns to recognize patterns in images and uses them to predict a label for each input image.

## The Three Pieces

### Convolution

- What the filter does: A filter (or kernel) is a small grid of weights, 3×3 here. It slides across the image and measures how strongly each patch matches the pattern it has learned.
- What a feature map is: The output of one filter sliding over the whole image. It's a grid of numbers showing where that pattern appeared and how strongly.
- What padding 1 does: It adds a border of zeros around the image so the filter can also be centered on the edge pixels. With a 3×3 filter, the output keeps the same height and width, and the edge information isn't lost.
- Channels: 1 → 16 → 32. A channel is one feature map, the output of one filter.
  - The input has 1 channel because the image is grayscale (one brightness value per pixel; RGB would have 3).
  - After conv1 there are 16 channels: 16 different filters, each looking for its own pattern.
  - Each conv2 filter looks at all 16 of those maps at once (3×3×16 = 144 weights), so it can detect combinations of the simple patterns from layer 1.
- Why sliding the same filter everywhere saves parameters: The same weights are reused at every position, so a pattern only has to be learned once and can then be found anywhere in the image. conv1 has 160 parameters, while a fully connected layer producing the same 16×28×28 output from 784 pixels would need about 9.8 million.

### ReLU

- ReLU is `max(0, x)`: negative values become 0 and positive values pass through unchanged. It reads as "this pattern isn't here".
- A convolution is linear, and two linear layers back to back are equivalent to one. The non-linearity between layers is what lets the network learn more complex patterns.

### Pooling

- What max pooling keeps: The strongest response in each 2×2 window of a feature map. If the pattern shows up anywhere in the window, it's still detected.
- What it throws away: The weaker responses and the exact position inside the window.
- Why shrink the image at all: Pooling halves the height and width (28 → 14 → 7).
  - It cuts computation and keeps the final linear layer small (1,568 inputs instead of 25,088 with no pooling).
  - It also means the next layer's 3×3 filter covers a larger part of the original image, so patterns can build on each other into bigger shapes, which gives a better guess at the end.

## Shapes Through My Model

| Step | Shape |
| --- | --- |
| Input image | `[B, 1, 28, 28]` |
| conv1 + ReLU | `[B, 16, 28, 28]` |
| pool | `[B, 16, 14, 14]` |
| conv2 + ReLU | `[B, 32, 14, 14]` |
| pool | `[B, 32, 7, 7]` |
| flatten | `[B, 1568]` (32 × 7 × 7) |
| linear | `[B, 10]` |

Parameters: conv1 160 (16 × 1×3×3 + 16) + conv2 4,640 (32 × 16×3×3 + 32) + linear 15,690 (1,568 × 10 + 10) = 20,490

## Why Not Just a Linear Layer on the Pixels?

- Parameter count if I did that: 784 × 10 + 10 = 7,850. That's fewer than my CNN, so the CNN's advantage isn't size.
- What a plain linear layer can't see: It treats every pixel as an independent input. It has no idea that neighboring pixels form a stroke, and the same digit shifted a few pixels looks completely different to it. A quick check of that setup gave about 92% validation accuracy, versus 98.6% for the CNN.

## Training Notes

- Loss takes raw logits because: `CrossEntropyLoss` applies softmax internally, so it expects raw scores.
- `eval()` vs `no_grad()`: `eval()` switches layers like dropout to their evaluation behavior (nothing changes in my model since it has none, but it's the right habit). `no_grad()` tells PyTorch not to track gradients, since we aren't doing backprop during validation.
- Why I keep the checkpoint with the lowest validation loss: Validation loss bounces around from epoch to epoch, and it can start rising if the model overfits. Saving the weights from the best epoch means I'm not stuck with whatever the last one happened to be.
- Validation vs test: Validation is for decisions: spotting overfitting, tuning hyperparameters, and choosing the checkpoint. The test set is only for the final honest score, used once at the end. If I change anything after seeing it, it's no longer a test.

## Mistakes I Made

- Softmax before `CrossEntropyLoss`: It already applies softmax, so I was applying it twice. Pass in the raw logits.
- Images were `uint8 [N, 28, 28]`: They needed a channel dimension (`unsqueeze`), a float conversion, and a divide by 255 to match the `[B, 1, 28, 28]` float input the model expects.
- The model wasn't on the GPU: I moved the batches to the GPU but not the model, so it crashed with a CPU/GPU tensor mismatch. Silly mistake. The fix is `CNN().to(device)`.
- Accuracy divided by batches instead of images: Accuracy has to count every image's prediction, not every batch's, so divide by the number of images.
- Re-running the data split would have leaked validation images into training: The split isn't seeded, so a rerun reshuffles everything and validation images could land in the training set. That's a very common leakage trap, so `prep_data.py` now skips the split if the files already exist.

## Results

- Test accuracy: 98.80% (9,880 of 10,000), test loss 0.0370
- Validation: best validation loss 0.0455. Validation accuracy was 98.60% at epoch 10 and stayed between 98.4% and 98.7% from epoch 5 on. The test score landing close to that means picking the checkpoint on validation didn't inflate it.
- Hardest digit: 7 (97.28%). The easiest was 1 (99.65%).
- Does it overfit? Do I need dropout? There were no signs of overfitting. Validation loss flattened and never rose over 10 epochs, and the model applied what it learned to digit images it had never seen, so dropout wasn't needed.

## LeNet-5 vs Mine

- Same core idea: convolution and downsampling repeated, then a classifier on top.
- Input: LeNet-5 takes 32×32; mine takes 28×28.
- Filters: LeNet-5 uses 5×5 filters with 6 then 16 feature maps; mine uses padded 3×3 filters with 16 then 32.
- Downsampling: LeNet-5 uses trainable subsampling; mine uses max pooling.
- Activation: LeNet-5 uses a scaled tanh; mine uses ReLU.
- Classifier: LeNet-5 goes 120 → 84 → 10 with an RBF output layer; mine is a single linear layer.
- Size: about 60,000 parameters versus 20,490.

## What I Still Don't Understand

- The concepts aren't complicated at all, but like many deep learning projects, tracking the shapes and how the image moves and transforms through the model is the hardest part to internalize. The training and data handling are nearly the same as every other project I've done. I just need to track the shapes through the model top to bottom a couple more times, and I've got it.

## Next

- Add the ViT I recently made to this repo, then move on to some papers on looped transformers before I head back to Japan for my break.
