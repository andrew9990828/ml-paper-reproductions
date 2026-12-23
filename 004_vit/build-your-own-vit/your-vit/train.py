##############################################################################
# Author:       Andrew Bieber <andrewbieber.work@gmail.com>
# Last updated: 2026-12-20
# File:         build-your-own-vit/your-vit/train.py
# Description:  Build-your-own ViT 2: loss, train step, evaluate (TODO 8-10)
##############################################################################

"""Part 2: train your ViT on EuroSAT satellite images.

Finish Part 1 first (python build-your-own-vit/your-vit/model.py must pass). Then write the three pieces that every
training script has:

    TODO 8   make_loss_and_optimizer   what are we trying to shrink, and who changes the weights?
    TODO 9   train_step                one forward pass, one backward pass, one weight update
    TODO 10  evaluate                  score the model on images it never trained on

Check with: python build-your-own-vit/your-vit/train.py

The checks use tiny fake data, so they run without a dataset. When they pass, the script trains your ViT for
a few hundred steps on EuroSAT (download it as the main README says) and prints the accuracy it reached.
"""

import copy
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the project root, for vit.dataset

from attention import run_checks
from model import ViT

STEPS = 300  # a short run on purpose: about 2 passes over the data
BATCH_SIZE = 128
LR = 3e-4


def make_loss_and_optimizer(model, lr=LR):
    """Return (loss_function, optimizer)."""
    # TODO 8:
    #   a) the loss: nn.CrossEntropyLoss() takes raw logits [B, classes] and integer labels [B].
    #      (It applies the softmax itself, which is why the model has none.)
    #   b) the optimizer: torch.optim.AdamW over every parameter of the model, with learning rate lr.
    #   c) return them as a pair
    raise NotImplementedError("TODO 8: write make_loss_and_optimizer")


def train_step(model, optimizer, loss_function, images, labels):
    """One weight update on one batch. Return the loss as a plain Python float."""
    # TODO 9:
    #   a) clear the old gradients (PyTorch adds new gradients to whatever is already there)
    #   b) forward pass: logits from the images, then the loss against the labels
    #   c) backward pass
    #   d) let the optimizer take its step
    #   e) return loss.item(), a number, so you don't keep the whole computation graph alive
    raise NotImplementedError("TODO 9: write train_step")


def evaluate(model, loader):
    """Score the model on a loader. Return (average loss per image, accuracy as a fraction from 0 to 1)."""
    # TODO 10:
    #   a) model.eval(), which turns dropout off
    #   b) no gradients while scoring: torch.no_grad()
    #   c) the loader gives you CPU tensors. Move each batch to the model's device: next(model.parameters()).device
    #   d) add up the loss with nn.functional.cross_entropy(..., reduction="sum") and the number of correct
    #      guesses (argmax of the logits == labels). Divide both by the number of images at the very end.
    #      (Why a sum? The last batch is usually smaller, so an average of batch averages is slightly wrong.)
    raise NotImplementedError("TODO 10: write evaluate")


# ---------------------------------------------------------------------------
# Checks. You don't need to edit anything below here.
# ---------------------------------------------------------------------------


def tiny_model(dropout=0.0):
    """A small ViT with the same code, so the checks run in a blink."""
    return ViT(num_classes=10, dim=48, depth=2, num_heads=3, dropout=dropout)


def check_loss_and_optimizer():
    model = tiny_model()
    result = make_loss_and_optimizer(model)
    assert isinstance(result, tuple) and len(result) == 2, "return two things: (loss_function, optimizer)"
    loss_function, optimizer = result
    assert isinstance(loss_function, nn.CrossEntropyLoss), "to pick one class out of several, use nn.CrossEntropyLoss"
    assert isinstance(optimizer, torch.optim.Optimizer), "the second thing should be an optimizer from torch.optim"
    given = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert given == {id(p) for p in model.parameters()}, "the optimizer has to be given every parameter of the model"
    assert optimizer.param_groups[0]["lr"] == LR, f"the default learning rate should be LR ({LR})"
    assert make_loss_and_optimizer(model, lr=1e-3)[1].param_groups[0]["lr"] == 1e-3, "use the lr argument you are given"


def check_train_step():
    torch.manual_seed(0)
    model = tiny_model()
    loss_function, optimizer = make_loss_and_optimizer(model)
    images, labels = torch.randn(8, 3, 64, 64), torch.randint(0, 10, (8,))

    # A copy of the model, updated the textbook way, to compare against.
    reference = copy.deepcopy(model)
    # Copy your optimizer too (same settings), but pointed at the reference model's parameters.
    reference_optimizer = copy.deepcopy(optimizer, {id(p): q for p, q in zip(model.parameters(), reference.parameters())})
    reference_loss = loss_function(reference(images), labels)
    reference_loss.backward()
    reference_optimizer.step()

    # Leave junk gradients behind, like a step that ran just before. Clearing them is train_step's job.
    for p in model.parameters():
        p.grad = torch.full_like(p, 100.0)
    before = [p.detach().clone() for p in model.parameters()]

    loss = train_step(model, optimizer, loss_function, images, labels)
    assert loss is not None, "train_step returned None. Is there a return?"
    assert isinstance(loss, float), f"return the loss as a plain float (loss.item()), got {type(loss).__name__}"
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters())), "no weight changed. Is the optimizer stepping?"
    assert abs(loss - reference_loss.item()) < 1e-5, f"expected loss {reference_loss.item():.4f}, got {loss:.4f}"
    for (name, p), q in zip(model.named_parameters(), reference.parameters()):
        assert torch.allclose(p, q, atol=1e-6), (
            f"{name} isn't what a correct update gives. Clear the old gradients first (they were left in on purpose)"
        )


def check_evaluate():
    torch.manual_seed(0)
    model = tiny_model(dropout=0.5)  # with dropout on, a model left in training mode gives a different answer each time
    sizes = (6, 6, 3)  # the last batch is smaller, like in real data
    batches = [(torch.randn(n, 3, 64, 64), torch.randint(0, 10, (n,))) for n in sizes]

    # Give the first batch the labels the model really predicts, so the accuracy is not just 0.
    model.eval()
    with torch.no_grad():
        batches[0] = (batches[0][0], model(batches[0][0]).argmax(1))
    model.train()  # and leave it in training mode, which evaluate() has to fix by itself

    tracked = []
    hook = model.register_forward_hook(lambda module, inputs, output: tracked.append(output.requires_grad))
    first = evaluate(model, batches)
    second = evaluate(model, batches)
    hook.remove()

    assert first is not None, "evaluate returned None. Is there a return?"
    assert tracked and not any(tracked), "gradients were tracked while scoring. Wrap the loop in torch.no_grad()"
    assert first == second, "the same model gave two different answers: dropout is still on. Call model.eval()"
    loss, accuracy = first
    assert isinstance(loss, float) and isinstance(accuracy, float), "return plain floats (use .item())"

    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(x) for x, _ in batches])
        labels = torch.cat([y for _, y in batches])
    expected_loss = nn.functional.cross_entropy(logits, labels).item()  # the mean over all 15 images
    expected_accuracy = (logits.argmax(1) == labels).float().mean().item()
    assert abs(loss - expected_loss) < 1e-4, (
        f"expected loss {expected_loss:.4f} (the average per image), got {loss:.4f}. "
        "The batches differ in size, so an average of batch averages isn't the average of the images"
    )
    assert abs(accuracy - expected_accuracy) < 1e-6, f"expected accuracy {expected_accuracy:.3f}, got {accuracy:.3f}"


CHECKS = [
    ("8. loss and optimizer", check_loss_and_optimizer),
    ("9. one training step", check_train_step),
    ("10. evaluation", check_evaluate),
]


def train():
    """Train for STEPS steps on EuroSAT, using your three functions."""
    from vit.dataset import get_loaders  # imported here, so the checks above need no data

    try:
        train_loader, val_loader = get_loaders("eurosat", BATCH_SIZE)
    except FileNotFoundError:
        print("\nThe checks pass, but the EuroSAT data isn't there yet. Set it up as the main README says (Data),")
        print("then run this again to train for real.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ViT(dropout=0.1).to(device)
    loss_function, optimizer = make_loss_and_optimizer(model)

    loss, accuracy = evaluate(model, val_loader)
    print(f"\nTraining on {device}. Before training: val loss {loss:.3f}, accuracy {accuracy:.1%}  (guessing: 2.30, 10%)")

    step = 0
    while step < STEPS:
        for images, labels in train_loader:
            model.train()  # evaluate() switches dropout off, so switch it back on
            train_loss = train_step(model, optimizer, loss_function, images.to(device), labels.to(device))
            step += 1
            if step % 50 == 0:
                print(f"step {step}: train loss {train_loss:.3f}")
            if step == STEPS:
                break

    loss, accuracy = evaluate(model, val_loader)
    print(f"After {STEPS} steps: val loss {loss:.3f}, accuracy {accuracy:.1%}")
    if accuracy > 0.40:
        print("\nYour ViT learned. A full run (100 epochs) reaches about 94.5%: see vit/train.py.")
    else:
        print("\nBelow 40%, which is lower than a working ViT gets in this time. If the checks pass, try a longer run (STEPS).")


if __name__ == "__main__":
    if run_checks(CHECKS):
        train()
