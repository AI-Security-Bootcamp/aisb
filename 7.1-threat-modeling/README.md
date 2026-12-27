# 7.1 — Threat modeling with adversary matrices

## What to expect

Participants first trace a system-specific MITRE ATLAS kill chain, then build a
frontier-lab adversary matrix spanning the bootcamp's model, application,
training, and infrastructure techniques.

**Suggested time:** 2 hours (30 minutes for 7.1.1, 90 minutes for 7.1.2 to 7.1.5)

**Order:** do this section last on Day 7. Its matrix collects the attacks of the whole week, including those of 7.2 and 7.3.

**Exercises:** [Open the participant instructions](section1_instructions.md)

| Area | Prerequisites coming in | Main learnings going out |
| --- | --- | --- |
| Engineering | - | Describe cross-system preconditions and postconditions precisely enough to connect attack steps |
| ML | The model lifecycle covered in Days 1–6 | Place model-, data-, application-, and infrastructure-layer techniques in one system model |
| Security | Threat modeling, attack chains, and defense in depth | Build an adversary matrix, trace an end-to-end chain, and analyze defensive coverage |
| Theory | - | Distinguish tactics from techniques and patchable weaknesses from inherent properties |

### Background

- Use the [MITRE ATLAS matrix](https://atlas.mitre.org/matrices/ATLAS) and review the READMEs for the numbered bootcamp sections.
- The [MITRE ATT&CK Enterprise matrix](https://attack.mitre.org/matrices/enterprise/) is a useful companion for conventional infrastructure techniques.
