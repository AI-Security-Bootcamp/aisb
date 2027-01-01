# 2.3 — AI-control protocols

## What to expect

Participants turn monitor scores into decisions by implementing trusted
monitoring, defer-to-trusted, and resampling policies, then compare their
safety–usefulness trade-offs.

**Suggested time:** 90 minutes

**Exercises:** choose one of [two ways to work](../README.md#completing-exercises):

- **Without Workspace:** [open the instructions](section3_instructions.md)
- **With Workspace:** run `aisb-workspace 2.3-control-protocols/section3_workspace.py` on the Day 2 VM ([how to connect](../2.2-monitoring/section2_instructions.md#connecting-to-the-day-2-vm))

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | `async`/`await` | Implement stateful control-policy decisions and analyze evaluation logs |
| ML | Decision thresholds and stochastic sampling | Explain how thresholds, replacement models, and repeated samples change system behavior |
| Security | Audit budgets, escalation policies, and residual risk | Design a protocol around attacker behavior rather than treating monitoring as the final control |
| Theory | AI-control trust models and safety–usefulness trade-offs | Reason about the safety–usefulness frontier and the assumptions under which each protocol helps |

### Background

- Complete [2.2](../2.2-monitoring/README.md) first.
- Read Sections 3.2–3.3 of [*AI Control: Improving Safety Despite Intentional Subversion*](https://arxiv.org/abs/2312.06942) and the abstract and introduction of [*Ctrl-Z: Controlling AI Agents via Resampling*](https://arxiv.org/abs/2504.10374).
- References: Python's [`asyncio` coroutines and tasks](https://docs.python.org/3/library/asyncio-task.html) and the [ControlArena reference](https://control-arena.aisi.org.uk/reference/).
