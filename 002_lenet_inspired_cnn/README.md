# LeNet Inspired CNN

Paper: [Gradient-Based Learning Applied to Document Recognition](https://leon.bottou.org/publications/pdf/ieee-1998.pdf)  
LeCun, Bottou, Bengio & Haffner, 1998. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

## Goal

Build a small convolutional network from scratch in PyTorch, in the spirit of LeNet, and use it to classify handwritten digits from MNIST.

This is not an exact reproduction of LeNet-5. The paper covers much more than the CNN itself (graph transformer networks, check reading, and more). The point of this project is to understand the core idea: small filters that slide over an image, pooling that shrinks it, and a classifier on top of the features. I wanted to build all of it myself and measure how well it works on data it has never seen.

## What each file does

| File | Purpose |
| --- | --- |
| `scripts/prep_data.py` | Downloads MNIST, splits the 60,000 training images into train and validation, and saves the official 10,000-image test set. |
| `cnn/model.py` | Defines the CNN: two convolution blocks and one linear layer. |
| `cnn/train.py` | Trains the model, validates after every epoch, saves the checkpoint with the lowest validation loss, and redraws the loss and accuracy plot as it goes. |
| `cnn/evaluate.py` | Loads a saved checkpoint and scores it on the test set. Run once, at the end. |
| `scripts/draw_architecture.py` | Draws the architecture diagram below. |
| `cnn-forward-pass.html` | An interactive walkthrough of one digit going through the network, layer by layer. Open it in a browser. It uses untrained example weights on four illustrated digits, so it shows the shapes and arithmetic and not the trained model's predictions. |

## Architecture

Two blocks of convolution, ReLU, and 2×2 max pooling, then a single linear layer that turns 1,568 features into 10 digit scores. The whole model has 20,490 parameters and uses no dropout.

![Andrew's CNN architecture, read from bottom to top](architecture.svg)

### How it differs from LeNet-5

| | LeNet-5 | This model |
| --- | --- | --- |
| Input | 32 × 32 (28 × 28 digit padded) | 28 × 28 |
| Convolutions | 5 × 5, 6 then 16 feature maps | 3 × 3 with padding 1, 16 then 32 feature maps |
| Downsampling | Trainable average-style subsampling | Max pooling 2 × 2 |
| Activation | Scaled tanh | ReLU |
| Classifier | Two fully connected layers (120, 84) and an RBF output layer | One linear layer, trained with cross-entropy |
| Parameters | About 60,000 | 20,490 |

## Data

MNIST, 28 × 28 grayscale digits, split three ways:

| Split | Images | Used for |
| --- | --- | --- |
| Training | 54,000 | Updating the weights |
| Validation | 6,000 | Watching training and choosing the best checkpoint |
| Test | 10,000 | One final evaluation. Never used to make a decision. |

The train and validation sets come from a random 90/10 split of the MNIST training set. The test set is the official MNIST test set. Images are stored as `uint8` and divided by 255 when loaded, so the model sees values from 0 to 1.

The split is not seeded, so `prep_data.py` only creates it once and skips it if the files already exist. Re-splitting would mix validation images into the training set.

## Training

| Setting | Value |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Batch size | 64 |
| Epochs | 10 |
| Loss | Cross-entropy on the raw logits |
| Checkpoint | The epoch with the lowest validation loss |

Validation runs after every epoch, and the plot is rewritten as training goes, so you can watch a run in `plots/<run name>.png`. An earlier 25-epoch run flattened out around epoch 9, so I used 10.

## Results

On the 10,000 held-out test images, using the best checkpoint:

- **Test accuracy:** 98.80% (9,880 of 10,000 correct)
- **Test loss:** 0.0370

Best validation loss was 0.0455, with validation accuracy around 98.6%. The test number is close to the validation number, so picking the checkpoint on validation did not inflate the score.

Accuracy by digit:

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test accuracy | 99.39% | 99.65% | 98.93% | 98.42% | 99.39% | 98.65% | 98.75% | 97.28% | 98.77% | 98.71% |

![Loss and validation accuracy over training steps](plots/final_run.png)

Validation loss drops quickly and then flattens without rising, so the model does not overfit in 10 epochs and does not need dropout. The 1 is the easiest digit and the 7 is the hardest.

## Run it

With the Python environment activated (PyTorch, torchvision, and matplotlib are required), run these from the repository root:

```bash
python 002_lenet_inspired_cnn/scripts/prep_data.py
python 002_lenet_inspired_cnn/cnn/train.py
python 002_lenet_inspired_cnn/cnn/evaluate.py final_run
```

- `prep_data.py` downloads MNIST into `data/` and writes the three splits to `data/data_sets/`.
- `train.py` writes the best weights to `data/weights/<RUN_NAME>.pt` and the plot to `plots/<RUN_NAME>.png`. Change `RUN_NAME` at the top of `train.py` for each run so earlier runs are not overwritten.
- `evaluate.py` takes the run name and defaults to `final_run`.
- The trained weights from my final run, `data/weights/final_run.pt` (about 85 KB), are included in the repo. You can run `evaluate.py` straight away to reproduce the test accuracy, without training first.

To redraw the architecture diagram: `python 002_lenet_inspired_cnn/scripts/draw_architecture.py`.

## Build your own

The [`skeleton/`](skeleton/) folder has the same files with the implementation removed and numbered TODOs in its place. Work through them to build, train, and test your own CNN. The names, layout, and flow match this project.

## Core mental model

```text
28 × 28 image
     ↓
Slide 16 small filters over it     →  16 maps of "where is this pattern?"
     ↓
Shrink it (max pool)               →  keep the strongest response in each 2 × 2 patch
     ↓
Slide 32 filters over those maps   →  combinations of simple patterns
     ↓
Shrink it again                    →  32 maps of 7 × 7
     ↓
Flatten and score each digit       →  10 numbers, biggest one wins
```

The first filters can only see small edges and strokes. The second layer looks at combinations of those, so it sees bigger shapes. The last layer is a plain linear layer that decides which digit those shapes add up to.

## How this was built

I wrote the model, the data split, and the first training loop. Claude helped with the later cleanup: the plotting and training-loop restructure, `evaluate.py`, the test split in `prep_data.py`, and the architecture diagram script. The forward-pass walkthrough page was generated with OpenAI Codex, as credited on the page itself.
