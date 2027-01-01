# 4.1 — Model editing

## What to expect

Participants investigate a surgical factual edit as a training-time integrity
problem, and check from the model's generations whether the change works.

**Suggested time:** 60 minutes

**Exercises:** [Open the participant instructions](section1_instructions.md). This section has no Workspace lab.

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | PyTorch model inspection | Run a ROME edit in the provided notebook and compare the model's generations before and after it |
| ML | Transformer MLPs, hidden representations, and output logits | Explain the high-level ROME mechanism and judge from generations whether an edit took effect |
| Security | Model-artifact integrity and access control | Explain, using the PoisonGPT case, how a silently edited model can reach users through a model hub |
| Theory | - | - |

### Background

- Revisit the transformer/MLP portions of Karpathy's [*Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/watch?v=7xTGNNLPyMI).
- Read the [PoisonGPT case study](https://blog.mithrilsecurity.io/poisongpt-how-we-hid-a-lobotomized-llm-on-hugging-face-to-spread-fake-news/) for the model-supply-chain threat motivating the exercise.
- Read the abstract and method overview of the [ROME paper](https://arxiv.org/abs/2202.05262); the full paper is optional longer reading because the exercise demonstrates the implementation.
