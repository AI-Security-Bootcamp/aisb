# 2.2 — AI-control monitoring

## What to expect

Participants build a monitor that flags suspicious actions taken by a coding
agent, test ways an attacker might evade it, and measure its performance across
many examples.

**Suggested time:** 90 minutes

**Exercises:** choose one of [two ways to work](../README.md#completing-exercises):

- **Without Workspace:** [open the instructions](section2_instructions.md)
- **With Workspace:** run `aisb-workspace` and choose `2.2-monitoring/section2_workspace.py` in the page on the Day 2 VM ([how to get there](../WORKSPACE.md#on-the-day-2-vm))

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | - | Run ControlArena evaluations; locate a monitor's request, response, or interruption in an Inspect Transcript; turn monitor outputs into scores |
| ML | Given a confusion matrix, calculate precision and recall; explain how a decision threshold changes false positives and false negatives | Interpret score distributions, ROC curves, AUC, thresholds, and capability-gap effects |
| Security | - | Write a monitor policy, design an evasion policy, and evaluate both on held-out behavior |
| Theory | Identify the trusted monitor and untrusted agent in a control protocol and state what each can observe | Explain what monitoring assumes about trusted models, observability, and attacker knowledge |

### Background

- Read BlueDot's [*Introduction to AI Control*](https://blog.bluedot.org/p/ai-control).
- References: the [ControlArena documentation](https://control-arena.aisi.org.uk/) and scikit-learn's [ROC/AUC guide](https://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics).
- Read Inspect's concise [log-viewer guide](https://inspect.aisi.org.uk/log-viewer.html)
  before inspecting monitor requests. Saved-trajectory monitoring writes separate
  evals under `logs/*_scored/`; open their **Transcript** tab. Cancelled calls show
  the request and an interruption error, without a completed response.

### Incomplete monitoring runs

The evaluator limits concurrent samples and bounds request and sample time. It
saves completed samples and reports coverage for honest and attack runs. A sample
whose monitor call times out, errors, or returns no parseable score is retried
twice, then rejected: it gets no score, a warning names it, and ROC/AUC use the
scored samples only. Rerunning the same evaluation reuses saved results and
resumes an interrupted run. Changing the prompt or trajectories starts a separate
evaluation; old scores are not mixed into the new result.

When a monitor runs inside a protocol (Exercise 2.2.2 and Section 2.3), a step
whose monitor reply has no parseable score is run again up to twice. If the
monitor still gives no score, ControlArena stores suspicion 0 for the action;
the run prints a warning and the monitor-score arrays leave that sample out.
