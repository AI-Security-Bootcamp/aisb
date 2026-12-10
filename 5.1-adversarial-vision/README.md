# 5.1 — Adversarial attacks on vision models

## What to expect

Participants apply autograd to optimize an input rather than model weights,
building targeted attacks under perturbation constraints and measuring the
success/visibility trade-off.

**Suggested time:** 75 minutes

**Exercises:** [Open the participant instructions](section1_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | PyTorch tensors and autograd | Load a classifier, differentiate with respect to input pixels, implement iterative constrained optimization, and convert a normalized model input back to an 8-bit image |
| ML | Classification logits and loss, L2/L∞ norms, input normalization, and eval mode | Explain targeted versus untargeted objectives and evaluate attack success across perturbation budgets |
| Security | - | State attacker knowledge/control, avoid overgeneralizing from one image, and test whether 8-bit rounding, JPEG and resizing break an attack |
| Theory | - | Explain why small norm-bounded changes can cross a model decision boundary without calling logits calibrated confidence |

### Background

- Required prework: the [PyTorch Blitz](https://docs.pytorch.org/tutorials/beginner/blitz/index.html), [*But what is a neural network?*](https://www.3blue1brown.com/lessons/neural-networks), and [*Gradient descent, how neural networks learn*](https://www.3blue1brown.com/lessons/gradient-descent).
- References: the PyTorch [autograd guide](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html). The official [adversarial-example tutorial](https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html) is an optional worked example because it substantially overlaps this section.
