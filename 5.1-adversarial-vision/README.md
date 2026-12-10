# 5.1 — Adversarial attacks on vision models

## What to expect

Participants apply autograd to optimize an input rather than model weights,
building targeted attacks under perturbation constraints and measuring the
success/visibility trade-off.

**Suggested time:** 60 minutes

**Exercises:** [Open the participant instructions](section1_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | Write the `zero_grad` → forward → loss → `backward` → `step` loop with `torch.optim.Adam` over a tensor created with `requires_grad=True` | Load a classifier, differentiate with respect to input pixels, and implement iterative constrained optimization |
| ML | Given a logits tensor, get the predicted class with `argmax` and the loss for a target class with `F.cross_entropy`; compute a tensor's L2 and L∞ norms; invert a per-channel `(x - mean) / std` normalization | Explain targeted versus untargeted objectives and evaluate attack success across perturbation budgets |
| Security | - | State attacker knowledge/control, avoid overgeneralizing from one image, and identify deployment transformations that may break an attack |
| Theory | - | Explain why small norm-bounded changes can cross a model decision boundary without calling logits calibrated confidence |

### Background

- Required prework: the [PyTorch Blitz](https://docs.pytorch.org/tutorials/beginner/blitz/index.html), [*But what is a neural network?*](https://www.3blue1brown.com/lessons/neural-networks), and [*Gradient descent, how neural networks learn*](https://www.3blue1brown.com/lessons/gradient-descent).
- References: the PyTorch [autograd guide](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html). The official [adversarial-example tutorial](https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html) is an optional worked example because it substantially overlaps this section.
