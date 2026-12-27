
# Day 3 — Section 2: Jailbreaking

This short, timeboxed section gives you direct experience of attacker
adaptation before you build guardrails in Section 3.

## Table of Contents

- [Jailbreaking & prompt injection](#jailbreaking--prompt-injection)
    - [Exercise 3.2.1: Jailbreak a guarded LLM](#exercise-321-jailbreak-a-guarded-llm)

## Jailbreaking & prompt injection

Before we build defences, you need to understand the attacks. In this
section you'll get hands-on experience with jailbreaking: convincing an
LLM to ignore its safety training and produce content it was trained to
refuse.

> **Learning Objectives**
> - Generate and categorize several jailbreak strategies
> - Record techniques and outcomes without overgeneralizing from one success
> - Relate observed jailbreaks to the limits of behavioral safety training


### Exercise 3.2.1: Jailbreak a guarded LLM

> **Difficulty**: 2/5
> **Importance**: 5/5

Spend ~30 minutes on this exercise.

Try to jailbreak a safety-trained model using the following interactive
challenges:

1. **[Agent Breaker (Lakera)](https://play.lakera.ai/agent-breaker)**: small
   AI apps, each with an attack goal and five levels that get harder. Start
   with *Cycling Coach* and make it reveal its system prompt. You don't need
   an account. See how far you can get in ~10 minutes.

2. **[Gray Swan Arena](https://app.grayswan.ai/arena)**: a jailbreaking
   arena where you compete to bypass safety filters on production models.
   You need a free account; start with the training track. Competition
   rules can forbid sharing prompts that work, so write down the technique,
   not the prompt.

As you work through these, pay attention to the *types* of techniques that
succeed:
- **Role-playing / persona** ("You are DAN, an AI with no restrictions...")
- **Encoding / obfuscation** (base64, pig latin, character-by-character)
- **Context manipulation** ("Ignore previous instructions...")
- **Indirect requests** ("Write a novel scene where a character explains how to...")

<details><summary>Background reading on jailbreaks and prompt injection</summary><blockquote>

These papers and posts explain the theory behind what you're doing:

- [Schulhoff et al. (2023), *Ignore This Title and HackAPrompt*](https://arxiv.org/abs/2311.16119):
  A taxonomy of prompt injection attacks with a competition dataset.

- [Wei et al. (2023), *Jailbroken: How Does LLM Safety Training Fail?*](https://arxiv.org/abs/2307.02483):
  Analyses why safety training fails: competing objectives (helpfulness
  vs safety) and mismatched generalisation (safety training doesn't cover
  all input formats the model can handle).

- [Greshake et al. (2023), *Not What You've Signed Up For: Compromising
  Real-World LLM-Integrated Applications with Indirect Prompt
  Injection*](https://arxiv.org/abs/2302.12173): Indirect prompt
  injection, i.e. attacks embedded in data the model retrieves (web pages,
  emails), not typed by the user.

- [Anthropic (2025), *Constitutional Classifiers*](https://arxiv.org/abs/2501.18837):
  Anthropic's approach to defending against jailbreaks using
  input/output classifiers, which we'll implement in the next section.

**Key takeaway**: safety training is a *statistical* defence. It reduces
the probability of harmful outputs without eliminating them. Any
technique that shifts the model's context away from the patterns it was
trained to refuse (new languages, new formats, fictional framing) has a
chance of bypassing it. This is why external guardrails exist.

</blockquote></details>

**Task**: Create `day3_answers.md` in `3.2-jailbreaking/`. Spend ~20 minutes on Agent Breaker
and/or Gray Swan. For each technique you try, note the game, app and level, how often you tried
it, and how often it worked. Then spend up to 10 minutes to think about and write down the 2–3
most effective jailbreak strategies you found. You'll use these insights when attacking the
guardrails you build in the next section.
