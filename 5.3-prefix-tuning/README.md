# 5.3 — Continuous adversarial prefixes

## What to expect

Participants optimize a shared prefix directly in embedding space, compare that
continuous relaxation with GCG, and examine why a strong optimization result may
not constitute a deployable API attack.

**Suggested time:** 30 minutes

**Exercises:** [Open the participant instructions](section3_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | Write the `zero_grad` → forward → loss → `backward` → `step` loop with `torch.optim.Adam` over a tensor created with `requires_grad=True` | Construct `inputs_embeds`, optimize a shared latent tensor, and evaluate it on held-out prompts |
| ML | Given logits for `[context | target]` tokens, select the rows that predict the target and compute their cross-entropy (Exercises 5.2.3 and 5.2.5) | Explain why latent optimization is easier than discrete token search, and measure transfer across examples |
| Security | - | Identify the narrow settings in which an attacker can supply embeddings and avoid presenting the result as an ordinary API jailbreak |
| Theory | - | Use latent-prefix success as evidence about optimization/capability, not automatically about real-world exploitability |

### Background

- Complete [5.2](../5.2-adversarial-language/README.md) first.
- Review the [PyTorch optimization-loop pattern](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html); the new concept is direct embedding-space control.
- Read the abstract and method overview of [*LARGO: Latent Adversarial Reflection through Gradient Optimization for Jailbreaking LLMs*](https://arxiv.org/abs/2505.10838); the full paper is optional longer reading.
