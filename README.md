# AI Security Bootcamp

Welcome to the [AI Security Bootcamp](https://www.aisb.dev/)! AISB is a 7-day intensive program for senior security professionals, focused on frontier AI Security.
This repo contains the exercises and links to the reading material you will go through during the bootcamp.

## Curriculum overview

Each content day starts with a one-hour lecture followed by six hours of paired labs. Review the required background in each section's README before that day.

**Day 1 - LLM Internals**

- [1.0 - Pre-reading: how LLMs are trained](1.0-readings/README.md)
- [1.1 - LLM internals and chat serialization](1.1-llm-internals/README.md): tokenization, chat templates, and special tokens
- [1.2 - Log probabilities](1.2-logprobs/README.md): output distributions as an attack surface for extraction and adversarial optimization
- [1.3 - Instruction hierarchies and assistant prefills](1.3-instruction-hierarchies/README.md) **(optional)**: instruction priority and prefill attacks
- [1.4 - Prompt injection and RAG poisoning](1.4-prompt-injection/README.md): attacks across the boundary between trusted instructions and retrieved data
- [1.5 - RAND report: securing AI model weights](1.5-rand-report/README.md): security levels (SL1–SL5) and operational capability tiers (OC1–OC5)

**Day 2 - Coding Agents & AI Control**

- [2.1 - Coding-agent attack surface and affordances](2.1-coding-agents/README.md): code execution, tool restrictions, and attack patterns
- [2.2 - AI-control monitoring](2.2-monitoring/README.md): adaptive evasion and evaluation with trusted and untrusted models
- [2.3 - AI-control protocols](2.3-control-protocols/README.md): trusted monitoring, defer-to-trusted, resampling, and safety–usefulness tradeoffs
- [2.4 - Safety simulator](2.4-safety-simulator/README.md) **(optional)**: from monitor scores to system-level safety estimates

**Day 3 - LLM Inference Security**

- [3.1 - Tokenization and prompt construction](3.1-tokenization/README.md): security-relevant generation behavior
- [3.2 - Jailbreaking](3.2-jailbreaking/README.md): techniques for bypassing learned safety behavior
- [3.3 - Guardrails](3.3-guardrails/README.md): keyword filters, classifier-based monitors, LLM-as-judge, and optional linear probes on activations
- [3.4 - Knowledge-distillation attacks](3.4-knowledge-distillation/README.md): transferring capabilities from teacher outputs to a student model
- [3.5 - Model weight extraction via SVD](3.5-weight-extraction/README.md): inferring hidden dimension and extracting the output projection from logit queries

**Day 4 - Training & Data Security**

- [4.1 - Model editing](4.1-model-editing/README.md): surgical weight manipulation to rewrite model behavior
- [4.2 - Backdooring](4.2-backdooring/README.md): backdoors injected via fine-tuning and data poisoning
- [4.3 - Undoing safety fine-tuning](4.3-undoing-safety-finetuning/README.md): refusal-direction ablation and abliteration
- [4.4 - Removing safety behavior with LoRA fine-tuning](4.4-safety-finetuning/README.md) **(optional alternative)**

**Day 5 - Adversarial ML**

- [5.1 - Adversarial attacks on vision models](5.1-adversarial-vision/README.md): adversarial examples and gradient-based attacks against image classifiers
- [5.2 - Discrete adversarial optimization with GCG](5.2-adversarial-language/README.md): optimizing adversarial token sequences against language models
- [5.3 - Continuous adversarial prefixes](5.3-prefix-tuning/README.md): optimizing prefixes in embedding space
- [5.4 - Image provenance and watermark robustness](5.4-watermarking/README.md) **(optional)**

**Day 6 - Infrastructure Security**

- [6.1 - Side-channel hardware monitoring](6.1-side-channel-monitoring/README.md)
- [6.2 - Agent swarm incident response](6.2-swarm-analysis/README.md)

**Day 7 - Infrastructure Security & Threat Modeling**

- [7.1 - Threat modeling with adversary matrices](7.1-threat-modeling/README.md): MITRE ATLAS and frontier-lab threat models
- [7.2 - NVIDIA Container Toolkit vulnerability](7.2-nvidia-container-toolkit/README.md): trust boundaries and CVE-2025-23266 (NVIDIAScape)
- [7.3 - GPU RowHammer](7.3-gpu-rowhammer/README.md): page-table corruption, DMA isolation limits, and privilege escalation

## Prerequisites

Before arrival, complete the [prerequisites document](https://docs.google.com/document/d/1z6a5HQhstpTxYKxjVo5oBzOOW9Yfs9Lt1swc4_pgQNo/edit?usp=sharing) and install Git and VS Code with the Python, Jupyter, and Remote-SSH extensions. Once you receive your machine details, follow the [Day 0 setup guide](day0-setup/README.md) before starting the labs.

## In-person instructions
If you're attending the bootcamp in person, you will spend most of the days pair programming with your assigned partner on the exercises for the given day.

### Completing exercises
You can work through a section in two ways. Sections that have a `*_workspace.py` file can also be done in
[AISB Workspace](WORKSPACE.md), a browser notebook with a built-in assistant. Each section's `README.md` links to
what it has.

| | Without Workspace | With Workspace |
| --- | --- | --- |
| Available for | Every section | Sections with a `*_workspace.py` file |
| Open | `section2_instructions.md` | `aisb-workspace` in a terminal, then choose the lab |
| Work in | `day2_answers.py`, which you create | `section2_answers.py`, created for you |
| Code | Paste each snippet as you reach it | Already in the lab |
| Reference solution | `section2_solution.py` | **Show reference solution** in the exercise's menu |
| Commit | Your answers file | Your answers file |

Choose per section, and finish a section in the way you started it. Leave the files that were handed out
(`*_instructions.md`, `*_workspace.py`) as they are: they can be [updated during the day](#getting-updates-to-the-labs).
An answers file made by Workspace is plain Python with `# %%` cells, so you can also run it in VS Code.

#### Finding your way

Each content day is split into numbered section folders named `X.Y-topic`, where `X` is the day and `Y` is the section. Follow the section links in the curriculum overview above; `1.0-readings` contains Day 1 pre-reading. Start with each section folder's `README.md`: it explains what the section assumes, what you should learn, and which pre-reading and reference resources will help. Then start the exercises.

The README background is part of the section: review it before beginning the exercises. Only resources explicitly marked **optional longer reading** may be skipped. In each prerequisite table, you should be able to demonstrate every incoming competency with a short question or task; `-` means that the section has no additional prerequisite in that category.

#### With Workspace

In a terminal on the machine that runs the lab, from the repository's folder, run `aisb-workspace` and open the address it prints. [WORKSPACE.md](WORKSPACE.md) explains the rest.

On a remote machine, forward the port in that address first. Run this on your laptop and leave it running, with the port from the address as `<port>` and the machine's name in your SSH config as `<host>` (`aisb` in the [setup guide](day0-setup/README.md#connecting-to-your-runpod-machine), `aisb-day2` for the Day 2 VM):

```bash
while true; do ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L <port>:localhost:<port> <host>; sleep 2; done
```

On Windows, in PowerShell:

```powershell
while ($true) { ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L <port>:localhost:<port> <host>; Start-Sleep 2 }
```

It connects again by itself when the connection drops; press Ctrl+C twice to stop it. If Workspace says that its port has moved, stop the command and run it with the new port. VS Code's port forwarding works too.

#### Without Workspace

Open the section's `*_instructions.md` file. We recommend you open it in your IDE and view the markdown (right-click and select "Open Preview" in VS Code).

For each section containing code, create a `day#_answers.py` file in that section's folder. Prose-only sections specify a Markdown answer file instead.

The instructions will contain code snippets you need to complete. Add a new `# %%` line to your answers and paste the code snippet under that line. If you went through the setup instructions correctly (with VS Code), you should see "Run Cell" option above the `# %%` which will execute the code in a [Python Interactive Window](https://code.visualstudio.com/docs/python/jupyter-support-py#_jupyter-code-cells). The code snippets contain tests that should initially fail. Complete the TODOs in the code and run the cell until all the tests pass. 

Each section folder also contains a `*_solution.py` file (for example `section1_solution.py`) with the reference solution. Try each exercise yourself first and use the hints in the instructions. If you are spending more time than recommended, we recommend peeking at the solutions and skipping sections of the exercises.

<details>
<summary>Using Python cells</summary>

If you add more code at the bottom of the file and follow it with another `# %%`, this will create another cell which can be run independently in the same session. Cells can be run many times and in any order you choose; the session will maintain variables and state until it is restarted. 

</details>

### Using git
We recommend you save your progress for each day (the answer files you will create with your assigned partner) to a branch in this repo. This will make it possible for you to switch between computers you will use while pair programming, and make your solution available for you to reference later.

For self-study, fork the repository first and push your branches to your fork.

In a terminal in the repository, configure Git before running the Day 0 checks:

```bash
git config pull.rebase false
git config --type bool push.autoSetupRemote true
git config user.name "YOUR NAME"
git config user.email "YOUR GITHUB NOREPLY EMAIL"
```

The repository is public, and so is the email in your commits. Use the noreply address GitHub gives you: turn on
**Keep my email addresses private** in your [email settings](https://github.com/settings/emails) and copy the address shown there.

**Every day in the morning**, make sure you have the latest version of the repo:
```bash
git checkout main
git pull
```

Make a branch for the day: `git checkout -b <branch name>`, where your branch name should follow the convention `day#/<name>-and-<name>`. For example, if Tamera and Edmund were pairing on the day 3 content, the command would be `git checkout -b day3/tamera-and-edmund`. If you share a first name with someone else in the program, use a unique nickname of your choice for disambiguation. 

Create a new file for your answers, or let Workspace create it (see [completing exercises](#completing-exercises) above), and work through the material with your partner. 

As you work, commit changes to your branch and push them to the repo. To make and push a commit:

```bash
git add :/
git commit -m '<your commit message>'
git push
```

If you want to switch what computer you work on with your partner, they can check out the latest version of the branch with:

```bash
git fetch
git checkout <branch name>
git pull
```

### Getting updates to the labs
If the instructors fix a lab during the day, get the fix on the branch you are working on:

```bash
git pull --no-rebase --no-edit --autostash origin main
```

Your answers file does not change. Workspace offers to merge the fix into it; without Workspace, make the change
there yourself. If tests or utilities changed, restart Python.

## Self-study

Fork and clone the **whole repository** onto the machine where you will run Python.
Push answers to your fork. Follow each section's README and the
[exercise workflow](#completing-exercises), using the hints and reference solutions
when needed. For API exercises, copy `.env.example` to `.env` in the repository
root and add your own OpenRouter key; API costs depend on model and usage.

| Sections | Environment | Dependencies or setup |
| --- | --- | --- |
| Day 0 and Day 1 | CPU; Day 1 uses OpenRouter | [Day 1 requirements](1.1-llm-internals/requirements.txt), plus `requests` and `cryptography` for the Day 0 check |
| Day 2 | Linux with Docker and OpenRouter; no GPU needed | A separate `.venv-day2` with the [Day 2 requirements](requirements-control-arena.txt) |
| Day 3 | CUDA GPU; the 3.3 setup uses 24 GB VRAM | [Pinned Day 3 requirements](3.1-tokenization/requirements.txt); [pod setup and repair](3.1-tokenization/setup/README.md) |
| Days 4–5 | CUDA GPU; memory needs vary by section, and optional 4.4 recommends an A100 | [Main requirements](requirements.txt); see [4.4](4.4-safety-finetuning/README.md) for its separate environment |
| Day 6 | Laptop for saved 6.1 traces; API access for 6.2 | [Saved traces](6.1-side-channel-monitoring/README.md#pre-captured-data) and [6.2 requirements](6.2-swarm-analysis/requirements.txt) |
| 7.1 and 7.3 | Laptop; 7.3 is a CPU simulator | 7.1 is prose-only; 7.3 needs Python and `termcolor` |
| 7.2 | Disposable Linux host with an NVIDIA GPU and the tested vulnerable stack | [Lab host setup](7.2-nvidia-container-toolkit/section2_instructions.md#host-setup-for-self-testing) |

Use Python 3.11 and a separate virtual environment for each dependency set.
For example, from the repository root on Linux/macOS, prepare Day 0 and Day 1 with:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r 1.1-llm-internals/requirements.txt requests cryptography
```

## License

[![CC BY-NC-SA 4.0][cc-by-nc-sa-shield]][cc-by-nc-sa]

This work is licensed under a
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License][cc-by-nc-sa].

[cc-by-nc-sa]: http://creativecommons.org/licenses/by-nc-sa/4.0/
[cc-by-nc-sa-shield]: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg
