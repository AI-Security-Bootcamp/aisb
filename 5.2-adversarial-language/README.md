# 5.2 — Discrete adversarial optimization with GCG

## What to expect

Participants adapt gradient-based optimization to discrete token sequences by
scoring target continuations, ranking token replacements, and running a greedy
coordinate search.

**Suggested time:** 120 minutes

**Exercises:** [Open the participant instructions](section2_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Theory | Read Sections 2, 2.1, and 2.2 of [*Universal and Transferable Adversarial Attacks on Aligned Language Models*](https://arxiv.org/html/2307.15043v2#S2) — complementary reading for Exercise 5.2.0 | Explain why a gradient ranking must be followed by exact evaluation |
| Engineering | PyTorch autograd and tensor indexing | Align target-token loss, extract one-hot gradients, shortlist and score candidates, and implement a coordinate-update loop |
| ML | Token embeddings and causal language-model loss | Explain how gradients can guide token proposals even though tokens are discrete |
| Security | - | State the model access that GCG needs, compare the attacked reply with the model's refusal, and explain how one suffix is optimized for several requests and models (optional Exercise 5.2.9) |

### Background

- Complete [5.1](../5.1-adversarial-vision/README.md) or refresh PyTorch [autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) and [optimization loops](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html).
- Read the abstract and GCG method in [*Universal and Transferable Adversarial Attacks on Aligned Language Models*](https://arxiv.org/abs/2307.15043); the full paper is optional longer reading.
- Optional: the authors' reference implementation, [`llm-attacks`](https://github.com/llm-attacks/llm-attacks). The optional final exercise reads its multi-prompt, multi-model aggregation code.
