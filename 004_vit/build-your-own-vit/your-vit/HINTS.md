# Hints

Try each TODO on your own first. The check that fails tells you a lot: read its message twice.
If you're still stuck, open the hints **one at a time**: the idea first, then the toy example, then the common bug.
The toy examples use different tensors from the real code on purpose, so you still have to do the translating.

The reference solution is in [`../../vit/`](../../vit/) (same file names). Peek only when you've given up.

A habit that saves hours: when a shape is wrong, `print(x.shape)` after every line.

---

## Part 1a: attention (`attention.py`)

### TODO 1: `split_heads`   `[B, N, D] -> [B, H, N, d]`

<details><summary>Hint 1: the idea</summary>

A head is just a slice of each token's features. With 192 features and 3 heads, head 0 gets features 0-63, head 1
gets 64-127, and so on. First cut the last dimension into `H` pieces. Then move the "which head" dimension next to
the batch, so every head holds all the tokens.
</details>

<details><summary>Hint 2: a toy example</summary>

```python
x = torch.arange(24).reshape(1, 3, 8)   # 1 batch, 3 tokens, 8 features
y = x.reshape(1, 3, 2, 4)               # cut the 8 features into 2 pieces of 4
print(y.transpose(1, 2).shape)          # [1, 2, 3, 4]: 2 pieces, each with all 3 tokens
```
</details>

<details><summary>Common bug</summary>

`x.reshape(1, 2, 3, 4)` straight from `[1, 3, 8]` gives the same final shape but scrambles the data, so the check
says "right shape, wrong order". The pieces must be cut **before** you move the dimension.
</details>

### TODO 2: `attention_weights`   two `[B, H, N, d] -> [B, H, N, N]`

<details><summary>Hint 1: the idea</summary>

Every token's query is compared with every token's key. A dot product measures how well they match. That gives one
score for each (query, key) pair: an `N x N` table per head. Then shrink the scores (divide by the square root of the
**head size** `d`, not of `D`) so the softmax doesn't get too sharp, and turn each row into percentages.
</details>

<details><summary>Hint 2: a toy example</summary>

```python
q = torch.randn(1, 3, 4)                # 3 queries of size 4
k = torch.randn(1, 3, 4)                # 3 keys of size 4
scores = q @ k.transpose(-1, -2)        # [1, 3, 3]: row i = how much query i likes each key
```
To compare one query with every key you need the key's last two dimensions swapped, so the sizes line up.
</details>

<details><summary>Common bug</summary>

Softmax over the wrong dimension. Each **row** (one query's scores over all the keys) must add up to 1, which means
`dim=-1`. With `dim=-2` the columns add up to 1 instead, and the check says "rows don't add up to 1".
</details>

### TODO 3: finish `forward`   `[B, N, D] -> [B, N, D]`

<details><summary>Hint 1: the idea</summary>

The weights say how much each token listens to every other token. Take that weighted average of the **values**
(`weights @ v`), which leaves you with `[B, H, N, d]`. Then undo TODO 1: move `N` back next to `B`, glue the heads'
pieces back into one long vector of size `D`, and pass it through `self.out` so the heads can mix their findings.
Don't forget `self.dropout` on the output.
</details>

<details><summary>Hint 2: a toy example (undoing the split)</summary>

```python
c = torch.arange(24).reshape(1, 2, 3, 4)   # like (weights @ v): [B, H, N, d]
t = c.transpose(1, 2)                      # [1, 3, 2, 4]: tokens first again
print(t.flatten(-2).shape)                 # [1, 3, 8]: the 2 heads glued back together
```
</details>

<details><summary>Common bug</summary>

Using `.view(1, 3, 8)` instead of `.reshape` or `.flatten`. After a transpose the tensor is no longer laid out in
memory the way `.view` needs, and PyTorch raises `view size is not compatible with input tensor's size and stride`.
</details>

---

## Part 1b: the model (`model.py`)

### TODO 4: `PatchEmbedding.forward`   `[B, 3, 64, 64] -> [B, 64, 192]`

<details><summary>Hint 1: the idea</summary>

`self.proj` is a convolution with the kernel the size of a patch and the same stride, so it looks at each patch exactly
once and turns it into one 192-number vector. Its output is a little feature map. A transformer wants a **list** of
tokens, so flatten the 8 x 8 grid into a line of 64, and put the token dimension before the feature dimension.
</details>

<details><summary>Hint 2: a toy example</summary>

```python
conv = nn.Conv2d(1, 5, kernel_size=2, stride=2)
f = conv(torch.arange(16.).reshape(1, 1, 4, 4))   # [1, 5, 2, 2]: 5 features on a 2 x 2 grid
print(f.flatten(2).shape)                          # [1, 5, 4]
print(f.flatten(2).transpose(1, 2).shape)          # [1, 4, 5]: 4 tokens, 5 numbers each
```
</details>

<details><summary>Common bug</summary>

Using `.reshape(B, 64, 192)` to fix the shape. It runs, but it mixes up features and positions, so the check says
"patches are out of order". Flatten, then transpose.
</details>

### TODO 5: `Embeddings.forward`   `[B, 64, 192] -> [B, 65, 192]`

<details><summary>Hint 1: the idea</summary>

`self.cls_token` is one learned vector, shape `[1, 1, 192]`. Every image needs its own copy in front of its patches,
so you need `B` of them. Attention can't tell tokens' positions apart, so you also **add** (not join) the learned
`self.positions`. Last, apply the dropout.
</details>

<details><summary>Hint 2: a toy example</summary>

```python
cls = torch.zeros(1, 1, 3)
cls = cls.expand(2, -1, -1)                              # [2, 1, 3]: one copy per image (-1 = keep the size)
tokens = torch.cat((cls, torch.ones(2, 4, 3)), dim=1)    # [2, 5, 3]: glued along the token dimension
print((tokens + torch.zeros(1, 5, 3)).shape)             # [2, 5, 3]: adding broadcasts over the batch
```
</details>

<details><summary>Common bug</summary>

Putting the CLS token at the end, or forgetting the positions: the check says "token 0 should be CLS + its position".
Joining the positions with `torch.cat` instead of adding them gives a tensor with too many tokens, and the check
shows the shape it got.
</details>

### TODO 6: `Block.forward`   `[B, 65, 192] -> [B, 65, 192]`

<details><summary>Hint 1: the idea</summary>

A block is two steps, and each one is "normalize, do something, **add the result back to what you started with**".
First step: attention. Second step: the MLP. Adding back is the skip connection, the same trick as in a ResNet. It lets
the original information flow straight through, however deep the model is.
</details>

<details><summary>Hint 2: the shape of the code</summary>

```python
x = x + something(norm(x))      # the pattern, with a made-up "something"
x = x + other(norm2(x))         # second step: it uses the x you just updated
```
</details>

<details><summary>Common bug</summary>

Writing `x = self.norm1(x)` and then adding to the normalized x: that adds the result back to the wrong thing. The
skip connection has to add to the x from **before** the norm. The checks say "a skip connection is missing" or
"the mlp should receive norm2 of the updated x".
</details>

### TODO 7: `ViT.forward`   `[B, 3, 64, 64] -> [B, classes]`

<details><summary>Hint 1: the idea</summary>

Follow the diagram in `model.py`: patches, then embeddings, then every block in order (`self.blocks` is a list),
then `self.norm`. The classifier only reads the CLS token, which is token 0. Return the head's output as it is.
</details>

<details><summary>Hint 2: a toy example (picking token 0)</summary>

```python
t = torch.arange(12).reshape(2, 3, 2)   # 2 images, 3 tokens, 2 features
print(t[:, 0])                          # [[0, 1], [6, 7]]: token 0 of each image, shape [2, 2]
```
</details>

<details><summary>Common bug</summary>

Adding a softmax at the end. `nn.CrossEntropyLoss` already does it (Part 2), so the model returns raw scores
called **logits**. The check says "return the head's output as is, with no softmax".
</details>

---

## Part 2: training (`train.py`)

### TODO 8: `make_loss_and_optimizer`

<details><summary>Hint 1: the idea</summary>

The loss says how wrong the model is, and for "which of 10 classes" that's cross-entropy. The optimizer is what turns
gradients into changes in the weights. It needs to be told which weights it owns, which means all of them.
</details>

<details><summary>Hint 2: a toy example</summary>

```python
logits = torch.tensor([[2.0, 0.1, 0.1]])       # the model is fairly sure it's class 0
print(nn.CrossEntropyLoss()(logits, torch.tensor([0])))   # small: it's right
print(nn.CrossEntropyLoss()(logits, torch.tensor([2])))   # big: it's wrong
```
`torch.optim.AdamW(some_module.parameters(), lr=...)` builds the optimizer.
</details>

### TODO 9: `train_step`

<details><summary>Hint 1: the idea</summary>

Five lines, always in the same order: clear the old gradients, forward, loss, backward, step. PyTorch **adds** new
gradients to old ones until you clear them, which is why the check leaves junk in the gradients on purpose.
</details>

<details><summary>Common bug</summary>

Returning `loss` instead of `loss.item()`. The tensor still holds the whole computation graph in memory, so a long
run slowly eats your RAM or GPU.
</details>

### TODO 10: `evaluate`

<details><summary>Hint 1: the idea</summary>

Scoring is training with everything dangerous switched off: `model.eval()` (no dropout), `torch.no_grad()` (no
gradients, so it's faster and uses less memory). Count right and wrong guesses, and add up the loss.
</details>

<details><summary>Hint 2: a toy example (why a sum, not an average of averages)</summary>

```python
# Two batches: 4 images with mean loss 1.0, and 1 image with loss 3.0
print((1.0 + 3.0) / 2)                  # 2.0: the average of the batch averages
print((4 * 1.0 + 3.0) / 5)              # 1.4: the average over the images (the real answer)
```
Add up the loss over images with `reduction="sum"`, and divide by the number of images once, at the end.
</details>

<details><summary>Common bug</summary>

Leaving the model in eval mode afterwards. The training loop in the script switches it back with `model.train()`, but
in your own scripts it's easy to forget, and the model then trains with dropout off.
</details>
