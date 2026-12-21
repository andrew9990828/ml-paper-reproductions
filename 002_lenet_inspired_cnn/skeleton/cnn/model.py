# =============================================================================
# Skeleton of: model.py   (fill in every TODO, then delete its raise line)
#
# MNIST digit classifier. Turn a 28 x 28 image into 10 digit scores and keep
# track of the shapes.
#
# Mental Model
#
# 1. A convolution filter slides over the image and produces a feature map
#    showing where a pattern appears.
# 2. Pooling shrinks each feature map, keeping the strongest response.
# 3. A linear layer turns the final features into 10 logits per image.
# =============================================================================
import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.in_channels = in_channels  # 1 because the images are grayscale
        self.num_classes = num_classes  # digits 0-9 = 10 classes
        # TODO 1: Create these attributes with exactly these names:
        #   self.activation  a ReLU
        #   self.conv1       Conv2d in_channels -> 16
        #   self.conv2       Conv2d 16 -> 32
        #   self.pool        ONE MaxPool2d(kernel_size=2, stride=2) you reuse
        #                    (pooling has no weights)
        #   self.linear      Linear to num_classes
        # Both convs use kernel_size=3, stride=1, padding=1. Padding 1 keeps
        # height and width the same.
        # Work out the Linear's input size yourself: trace 28 through two
        # poolings, then multiply by the number of channels. Don't guess it.
        raise NotImplementedError("TODO: define the layers")

    def forward(self, x):
        # TODO 2: x is [B, 1, 28, 28]. Run conv -> ReLU -> pool, twice.
        # Check the shape after each step: [B,16,28,28] -> [B,16,14,14] -> ...
        # Then flatten everything except the batch dimension (start_dim=1)
        # and apply the Linear. Return raw scores [B, 10]. No softmax here:
        # the loss function does that for you.
        raise NotImplementedError("TODO: run the forward pass")


if __name__ == "__main__":
    # Shape check. Do this before you train anything.
    cnn = CNN()
    print(cnn(torch.zeros(2, 1, 28, 28)).shape)  # expect torch.Size([2, 10])
    print(sum(p.numel() for p in cnn.parameters()))  # expect 20490
