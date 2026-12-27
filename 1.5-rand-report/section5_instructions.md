
# Day 1 — Section 5: RAND Report — Securing AI Model Weights

This discussion uses RAND's security-level and adversary-capability frameworks to
reason about protecting frontier-model weights. The goal is to connect security
controls to explicit assets, environments, and attacker capabilities.

## Table of Contents

- [Content & Learning Objectives](#content--learning-objectives)
    - [RAND security levels and operational capacities](#rand-security-levels-and-operational-capacities)
- [Setup](#setup)
- [RAND framework: understanding the threat landscape](#rand-framework-understanding-the-threat-landscape)
    - [Exercise 1.5.1: Operational Capacity Classification](#exercise-151-operational-capacity-classification)
    - [Exercise 1.5.2: Security Level Mapping](#exercise-152-security-level-mapping)
- [Summary](#summary)
    - [Further Reading](#further-reading)

## Content & Learning Objectives

### RAND security levels and operational capacities

> **Learning Objectives**
> - Distinguish RAND operational-capacity levels (OC1–OC5)
> - Apply security levels (SL1–SL5) to concrete model-weight environments
> - Justify a control level using an explicit adversary and protected asset


## Setup

This is a prose/discussion section; there is no code to run. Create
`day1_answers.md` in `1.5-rand-report/` and record your classifications,
assumptions, and evidence there.

Before beginning, use the [required reading guide](README.md#background) for
RAND's *Securing AI Model Weights*: read printed pp. v–vi, 9–10, 14–18, and 21–23,
then skim pp. 24–32. The guide includes direct PDF links and what to focus on.
Page references below use the report's printed numbering; PDF viewer page
numbers are 10 higher for the main text (for example, printed p. 10 is PDF page 20).


## RAND framework: understanding the threat landscape

### Exercise 1.5.1: Operational Capacity Classification

> **Difficulty**: 2/5
> **Importance**: 5/5

**Task**: Use [pp. 9–10, especially Figure 4.1](https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf#page=19)
for the OC classifications and budgets, and [pp. 14–18, especially Table 5.2](https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf#page=24)
for attack feasibility across OC levels.

**Questions for Group Discussion:**
1. According to RAND, what distinguishes OC4 from OC5 threat actors?
2. Which OC level can realistically compromise GPU firmware supply chains?
3. How does RAND estimate the cost difference between OC2 and OC5 operations?

<details>
<summary><b>Answers</b></summary><blockquote>

1. OC4: about 100 people, one year, up to $10 million; the top nations can run more than 100 such operations a year. OC5: about 1,000 people who are years ahead of the public state of the art, several years, up to $1 billion, for a handful of top priorities (p. 10).
2. OC3 and up, by the closest rows of Table 5.2. RAND has no row for GPU firmware, but two supply chain rows include GPUs (pp. 53, 64): "Intentional ML supply chain compromise" and "Services and equipment the organization uses". Both score 1, 2, 4, 5, 5 for OC1 to OC5 (p. 16).
3. By budget: up to $10,000 against up to $1 billion, 100,000 times as much (p. 10).

</blockquote></details>

**Group Exercise**: Use Figure 4.1 and Table 5.2 to classify each scenario. Give the lowest OC level that is likely to succeed (a score of 4 or 5):

- **Scenario A**: Social engineering attack against ML researchers to steal cloud credentials
- **Scenario B**: Custom hardware implant placed during chip manufacturing
- **Scenario C**: Insider threat using legitimate access to copy model checkpoints
- **Scenario D**: Advanced persistent threat with multiple zero-day exploits

<details>
<summary><b>Answer Key (RAND Classifications)</b></summary><blockquote>

Scores are for OC1 to OC5, from Table 5.2.

- **Scenario A**: **OC2** - "Social engineering" scores 3, 4, 5, 5, 5 (p. 15)
- **Scenario B**: **OC3** - "Services and equipment the organization uses" scores 1, 2, 4, 5, 5 (p. 16). This row covers everything from GPUs to printers (p. 64). RAND has no separate score for an implant made at the chip factory, so OC4 or OC5 is a fair answer if you say why
- **Scenario C**: **OC3** - By definition: insiders belong to OC3, while OC1 and OC2 start without access to the organization (p. 10)
- **Scenario D**: **OC4** - "Direct access to zero-days at scale" scores 1, 1, 2, 4, 5. "Finding and exploiting individual zero-days" already scores 4 at OC3 (p. 15)

**Key RAND Insight**: Supply chain attacks don't need a nation-state. Through equipment and services, or through third-party code, they already score 4 out of 5 for OC3 (Table 5.2, p. 16).

</blockquote></details>

### Exercise 1.5.2: Security Level Mapping

> **Difficulty**: 3/5
> **Importance**: 4/5

**Task**: Use [pp. 21–23](https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf#page=31)
for the SL1–SL5 framework (Figure 6.1 on p. 22) and the five environments (p. 23).
Compare the benchmark controls on [pp. 24–32](https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf#page=34),
especially SL3–SL5 on pp. 27–32.

**Analysis Questions:**
1. What are the five environments that RAND identifies?
2. Does RAND say at what model capability SL4 becomes necessary? What should the choice depend on (p. vi)?
3. Which security level asks for protection equivalent to that required for Top Secret information?

<details>
<summary><b>Answers</b></summary><blockquote>

1. Model training, research, internal deployment, public API and on-premises deployment (p. 23).
2. No. The choice depends on what the model can do, whether that threatens national security or competitiveness, and whether others already offer the same (p. vi).
3. SL5 (Table 6.5, p. 31).

</blockquote></details>

**Mapping Exercise**: Based on the RAND framework, assign appropriate security levels:

| Environment | Current Practice | Your SL | Justification |
|-------------|-----------------|------------------------|---------------|
| Research Lab (Pre-training) | Standard enterprise security | ? | ? |
| Production Training (Frontier Model) | Enhanced cloud security | ? | ? |
| Public API Deployment | SOC 2 compliance | ? | ? |
| Internal Model Testing | Basic access controls | ? | ? |
| On-Premises Inference | Hardware security modules | ? | ? |

<details>
<summary><b>Example Answer (ours: RAND assigns no levels to environments)</b></summary><blockquote>

| Environment | Example SL | Why |
|-------------|------------------------|---------------------------|
| Research Lab (Pre-training) | **SL2-SL3** | Pre-publication research requires enhanced protection but not maximum security |
| Production Training (Frontier Model) | **SL4-SL5** | Highest value target |
| Public API Deployment | **SL3** | Deployed models need high protection but operational considerations limit SL4+ |
| Internal Model Testing | **SL3** | Internal deployment with controlled access to model capabilities |
| On-Premises Inference | **SL2-SL3** | Depends on model capability and deployment context |

Different levels only make sense for different models: a second, less secure copy of the same weights is enough to lose them (p. 33).

**RAND Key Quote**: "Achieving SL5 is currently not possible. Realizing all SL5 measures will likely require assistance from the national security community." (p. 32)

</blockquote></details>

## Summary

- Operational-capacity levels describe what an adversary can realistically do.
- Security levels describe progressively stronger environments for protecting model weights.
- A useful recommendation names the protected asset, adversary capability, assumptions, and residual risk.

### Further Reading

- RAND, [*Securing AI Model Weights*](https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf)
- Optional supporting discussion: [RAND and IAPS material](optional-iaps-discussion.md)
