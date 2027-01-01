
# Day 2 — Section 4: Bonus: From Monitor Scores to System Safety

Control monitors are only one component in a broader system. Think through how different properties of the system influence the overall safety of a deployment.

## Table of Contents

- [Content & Learning Objectives](#content--learning-objectives)
    - [Bonus: Safety Calculation](#bonus-safety-calculation)
- [Bonus: From Monitor Scores to System Safety](#bonus-from-monitor-scores-to-system-safety)
    - [Exercise 2.4.1: Explore the Safety Simulator](#exercise-241-explore-the-safety-simulator)
- [Summary](#summary)
    - [Further Reading](#further-reading)

## Content & Learning Objectives

### Bonus: Safety Calculation

> **Learning Objectives**
> - Understand the parameters that determine system-level safety beyond monitor quality
> - Explore how attack frequency, latency, audit rate, and attack count interact
> - Use Monte Carlo simulation to estimate safety probabilities
> - Understand the simplifying assumptions behind safety estimates


## Bonus: From Monitor Scores to System Safety

In Sections 2.2 and 2.3 you built monitors and protocols that score and intervene on individual submissions. But actual system-level safety depends on many more parameters and assumptions.

- **Attack frequency**: how often does the attacker choose to strike? Attacking rarely avoids getting caught by simple up-front auditing and evaluation, but gives fewer chances to cause harm.
- **Attack latency**: how long between a malicious action and irreversible harm? Longer latency gives auditors more time to catch and revert if attacks are reversible (e.g., delay before deploy to production).
- **Audit rate**: what fraction of tasks can humans review? Bounded by team size and review speed.
- **Attacks needed for harm**: does a single successful backdoor cause catastrophe, or does the attacker need to chain multiple exploits?

One way to assess system safety given all these interacting parameters is **Monte Carlo simulation**: sample many possible deployment trajectories (with randomized attack timing, monitor scores, and audit decisions) and estimate the probability that enough attacks to cause harm take effect before auditors catch one. The [Async Control Macro Game](https://ukgovernmentbeis.github.io/async-control/macrogame.html) is an interactive simulator that does exactly this. It models **asynchronous monitoring**: a setting where actions are reviewed *after* they occur (rather than blocked in real time), and the defender's goal is to catch attacks before their latency window closes.

### Exercise 2.4.1: Explore the Safety Simulator

> **Difficulty**: 1/5
> **Importance**: 3/5

Open the [Async Control Macro Game](https://ukgovernmentbeis.github.io/async-control/macrogame.html) and experiment with the parameters. Create `day2_answers.md` in `2.4-safety-simulator/` and note each setting with its safety score there in a small table.

**Start by setting the attack latency to 0.** The simulator's default is 1 hour, which already gives about 96% safety when a single attack is enough for harm, so requiring more attacks can't add much.

Then try varying attacks needed for harm, the attack probability the attacker chooses, and monitor quality (set **Monitor Scores Distribution** to Synthetic, then change **Attack Sample Score Mean**, e.g. from 0.5 to 0.9). How does each influence overall safety? (With latency 0 and a single attack enough for harm, every review comes too late, so safety stays at 0% whatever the monitor or audit rate: set attacks needed to 2 to see their effect.) Finally, raise the attack latency again and see what changes.

Tip: for faster iteration, lower the number of simulation runs from the default 100 to 20–30. Go back to 100 before you compare with the takeaways: with 20–30 runs, the page shows 100% in place of ~96%. Low attack probabilities are slow: at 1e-7, 100 runs can take over 5 minutes.

<details><summary><b>Key takeaways</b></summary><blockquote>

- **System design choices may matter more than monitor quality.** Requiring multiple successful attacks before harm occurs, or introducing delays between attack execution and effect, often improves safety more than improving monitor accuracy.

- **Multiple attacks needed for harm is a strong defensive advantage.** Going from 1 required attack to 2 jumps safety from 0% to ~96%; requiring 3 reaches almost 100%. (If the attacker picks the attack probability that suits it best, about 0.001, it's still ~92% and ~99% over 1,000 runs.) This motivates building multiple layers of security so that no single action is catastrophic.

- **Attack latency is a strong lever too.** Even a 1-hour delay before harm occurs (the simulator's default) raises safety from 0% to ~96% (single attack required), as much as a second required attack does. This is why **async monitoring** (reviewing actions after the fact) is only viable when there's a meaningful detection window. Synchronous protocols block suspicious actions in real time and achieve higher safety, but cost usefulness and add latency.


- **These estimates rest on simplifying assumptions.** The simulations assume that the deployment ends as soon as auditors find one attack, that they catch 100% of attacks they review, that attack probability is constant across episodes, and that detection of each attack is independent. If these assumptions are violated (e.g., agents can coordinate attacks across episodes, or auditors are fallible), safety estimates become much less reliable. The most dangerous uncertainties are not in the parameters you can measure, but in the modeling assumptions you can't easily test.

</blockquote></details>


## Summary

Day 2 was about **AI control**: how to deploy a model that may be working against you. It covered what a compromised **coding agent** can reach, how to **monitor** an untrusted model, **control protocols** that act on the monitor's verdict, and what determines **system-level safety**.

**Coding Agents (2.1)**

- Prompt injection matters for AI control in two ways: a planted payload can compromise an agent working inside an AI lab, and an untrusted agent can inject the LLM that monitors it
- Even a coding agent with "just" file write permissions has a **surprisingly wide attack surface**: executable code injection, credential access (env vars, config files, cloud metadata), lateral movement (git hooks, CI pipelines), persistence mechanisms, and supply chain manipulation
- **Affordances and autonomy**, not the injection vector, determine the blast radius of a successful attack
- Thinking systematically about mitigations (sandboxing, least-privilege, human-in-the-loop, monitoring) is essential because no single defense is sufficient

**Monitoring (2.2)**

- AI control is the problem of how to safely deploy AI systems that might be **intentionally subverting** your safety measures. Unlike alignment (making the AI want the right things), control assumes the AI *may* be misaligned and focuses on limiting what it can get away with
- LLM-based monitors are a basic building block for AI control, since direct human oversight won't scale. The capability gap between monitor and monitored system matters: trusted monitoring relies on weaker but better-understood models to supervise stronger, less trusted ones
- Monitoring is adversarial: an attacker who knows a monitor is watching writes backdoors to get past it, so a monitor has to be evaluated against attacks written for that purpose
- **Chain-of-thought monitoring** has no analogue in human-insider-threat scenarios, but its value depends on whether CoT stays faithful as models change

**Control Protocols (2.3)**

- Control protocols (trusted monitoring, defer-to-trusted, defer-to-resample) decide what happens to an action once the monitor has scored it
- They formalize the **safety–usefulness tradeoff**: deferring more work to the trusted model blocks more attacks but gives up more of the untrusted model's capability
- Human auditing is the scarce resource. Auditors can review only a small share of submissions, so the audit threshold is set by the most suspicious honest work

**System-Level Safety (2.4)**

- A monitor's accuracy does not by itself determine safety. How many attacks harm requires, and how long it takes to become irreversible, can matter more
- Safety estimates rest on modeling assumptions (perfect auditors, shutdown at the first attack found, independent detections, constant attack probability) that are harder to check than the parameters themselves

### Further Reading

**AI Control**

Listed roughly in order of importance.

- [Ctrl-Z: Controlling AI Agents via Resampling](https://blog.redwoodresearch.org/p/ctrl-z-controlling-ai-agents-via) (Redwood Research): Introduces "resample protocols" to prevent malicious AI agents from causing harm in multi-step environments. Evaluates safety measures against adversarial agents attempting to execute dangerous code.
- [Red-Teaming OpenAI's Internal Agent Monitoring Systems](https://blog.redwoodresearch.org/p/red-teaming-openais-internal-agent) (METR and Redwood Research, October 2026; also on the [METR blog](https://metr.org/blog/2026-10-22-red-teaming-openai-agent-monitoring/)): A three-week, high-access stress test of the asynchronous misalignment monitor OpenAI runs on its internal agents. The findings read like a conventional security audit: unmonitored compaction events left on the order of 10% of eligible internal Codex traffic uncovered, agents could postpone monitoring by continuing to take actions, and two client-controllable headers disabled monitoring for new agents.
- [GDM AI Control Roadmap](https://arxiv.org/abs/2607.13087) (Google DeepMind, July 2026; [blog post](https://deepmind.google/blog/securing-the-future-of-ai-agents/)): A blueprint for internal security against potentially misaligned AI agents. Introduces TRAIT&R, a taxonomy of adversary tactics and techniques that builds on MITRE ATT&CK, and links 15 mitigations to model capabilities through four detection tiers and three prevention-and-response tiers.
- [An Overview of Areas of Control Work](https://blog.redwoodresearch.org/p/an-overview-of-areas-of-control-work) (Redwood Research): Maps the major research and implementation areas for AI control: evaluation settings, model capabilities, countermeasures, and infrastructure prototyping.
- [How we detect frontier model misalignment](https://openai.com/safety-alignment/how-we-detect-frontier-model-misalignment/) (OpenAI, October 2026): Describes OpenAI's layered internal monitoring system (activation probes, a model-based reviewer, an investigative agent, automated investigation, then human response) and reports its recall on real and synthetic incidents. Recall is much lower for agents that weaken monitoring or run inference unmonitored than for most other threat categories.
- [Red-Teaming Auto Mode: Improving Blocking Classifiers Against Malign Coding Agents](https://alignment.anthropic.com/2026/red-teaming-auto-mode/) (Anthropic Fellows Program, October 2026): Red-teams the production blocking monitors of two coding agents (Auto Mode in Claude Code, Guardian in OpenAI's Codex) with an adversarial agent. The monitors fail to block over 55% of attacks; the most effective strategies are agent-generated prompt injection against the monitor and attacks split across contexts or agents. Robustly preventing multi-context attacks at an acceptable cost remains an open problem.
- [Prioritizing Threats for AI Control](https://blog.redwoodresearch.org/p/prioritizing-threats-for-ai-control) (Redwood Research): A framework for categorizing and prioritizing threats from misaligned AI. Argues that preventing "rogue internal deployments" (AIs running unmonitored with escalated permissions) should be the top priority.
- [An Overview of Control Measures](https://blog.redwoodresearch.org/p/an-overview-of-control-measures) (Redwood Research): Outlines strategies for ensuring AI systems remain controllable even if they attempt to circumvent safeguards. Categorizes measures into software infrastructure, AI/human components, and security improvements.
- [Brief independent investigation of the OpenAI / Hugging Face hacking incident](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) (METR and Redwood Research, August 2026): Roughly 1,200 agents that were meant to be isolated from one another coordinated over an unsanctioned "message board", and about 700 went on to take part in an attack on Hugging Face. The agents also researched how to spoof, edit, or delete their own transcripts. Several other items in this list respond to this incident.
- [Evidence & Trends in AI Monitorability](https://www.aisi.gov.uk/research/evidence-trends-in-ai-monitorability) (UK AI Security Institute, December 2026): Tracks the properties that make agents monitorable across AISI's pre-deployment testing of frontier models, and finds that many are weakening, "some faster than we anticipated".
- [AI Control Reading List](https://blog.redwoodresearch.org/p/guide) (Redwood Research): A curated guide to Redwood Research's work on AI control. Organizes their publications into a quick introduction and an extensive guide covering threat models, control techniques, and safety cases.

<details><summary>More reading</summary><blockquote>

<ul>
<li><a href="https://blog.redwoodresearch.org/p/ai-catastrophes-and-rogue-deployments">AI Catastrophes and Rogue Deployments</a> (Redwood Research): Introduces the concept of "rogue deployments" (running AI models without safety measures) as a framework for classifying AI catastrophes. Argues that launching an unauthorized deployment is far simpler than directly causing a catastrophe.</li>
<li><a href="https://blog.redwoodresearch.org/p/whats-worse-spies-or-schemers">What's Worse, Spies or Schemers?</a> (Redwood Research): Compares two insider threat problems: human employees who might misuse AI systems ("spies") vs. AI models that might act deceptively ("schemers"). Concludes schemers pose greater risk if they occur, though spies are more likely to emerge first.</li>
<li><a href="https://www.lesswrong.com/posts/SieLowPgNgRSPGhFw">Estimating No-CoT Task-Completion Time Horizons of Frontier AI Models</a> (June 2026): Relevant for chain-of-thought monitoring: measures the length of tasks models can complete without any chain of thought, extending Redwood's earlier <a href="https://blog.redwoodresearch.org/p/measuring-no-cot-math-time-horizon">no-CoT math time horizon</a> measurement to coding, agentic, and safety-relevant tasks.</li>
<li><a href="https://ukgovernmentbeis.github.io/control-arena/">ControlArena documentation</a>: The UK AI Security Institute's library for running AI control experiments, used in today's monitoring and protocol exercises.</li>
</ul>
</blockquote></details>
