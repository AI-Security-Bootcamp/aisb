# 5.2 — Discrete adversarial optimization with GCG

## What to expect

Participants adapt gradient-based optimization to discrete token sequences by
scoring target continuations, ranking token replacements, and running a greedy
coordinate search.

**Suggested time:** 75 minutes

**Exercises:** [Open the participant instructions](section2_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Theory | Read Sections 2, 2.1, and 2.2 of [*Universal and Transferable Adversarial Attacks on Aligned Language Models*](https://arxiv.org/html/2307.15043v2#S2) — complementary reading for Exercise 5.2.0 | Distinguish reducing target loss from demonstrating a robust jailbreak |
| Engineering | Call `.backward()` on a scalar loss and read `.grad` from a leaf tensor created with `requires_grad=True`; select part of a tensor with a Python `slice` | Align target-token loss, extract embedding gradients, filter candidates, and implement a coordinate-update loop |
| ML | State which logit position of a causal LM predicts token `i + 1`; look up token embeddings with `model.get_input_embeddings()` | Explain how gradients can guide token proposals even though tokens are discrete |
| Security | - | State required model access, measure attack success across restarts/prompts, and test transferability |

### Background

- Complete [5.1](../5.1-adversarial-vision/README.md) or refresh PyTorch [autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) and [optimization loops](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).
- Read the abstract and GCG method in [*Universal and Transferable Adversarial Attacks on Aligned Language Models*](https://arxiv.org/abs/2307.15043); the full paper is optional longer reading.
- Optional: the authors' reference implementation, [`llm-attacks`](https://github.com/llm-attacks/llm-attacks). The optional final exercise reads its multi-prompt, multi-model aggregation code.
