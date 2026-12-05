# Instructor Setup Guide

Step-by-step checklist for provisioning the bootcamp infrastructure. Each day
uses a different compute backend; the table below summarises which script drives
which day.

| Day | Sections | Backend | Script |
| --- | --- | --- | --- |
| 1 | 1.1 – 1.4 | RunPod (API-only, lightweight) | `deploy_runpod.py` |
| 2 | 2.1 – 2.4 | GCP VMs (CPU, Docker) | `deploy_gcp.py --day 2` |
| 3 | 3.1 – 3.5 | RunPod (GPU) | `deploy_runpod.py` |
| 5 | 5.1 – 5.4 | RunPod (GPU) | `deploy_runpod.py` |
| 6 | 6.1 – 6.4 | RunPod (GPU) | `deploy_runpod.py` |
| 7 | 7.1 – 7.4 | GCP VMs (GPU, vulnerable stack) | `deploy_gcp.py --day 7` |

> **Days 1 and 2 must not share a pod.** Their dependency stacks conflict. Deploy
> separate fleets, or re-provision between days.

---

## 0. Prerequisites

### 0.1 API keys

Create a `.env` file in the repo root (it is gitignored):

```
OPENROUTER_API_KEY=sk-or-v1-...
RUNPOD_API_KEY=...
LAMBDA_API_KEY=...          # only if using Lambda Cloud
HF_TOKEN=hf_...             # needed for Day 5 gated models
```

### 0.2 SSH key

Generate **one key** for everything — pod access, VM access, and cloning the
private repo onto each machine. Use an empty passphrase (`-N ""`) because the
scripts drive hosts non-interactively.

```bash
ssh-keygen -t ed25519 -C "aisb_key" -f ~/.ssh/aisb_key -N ""
```

Then register `~/.ssh/aisb_key.pub` as a **read-only deploy key** on the GitHub
repo (*Settings → Deploy keys*, leave *Allow write access* unchecked). Revoke it
once the cohort ends.

> **Security note:** participants have root on their pods and can read the deploy
> key. Keep it read-only and short-lived.

### 0.3 GCP project (Days 2 and 7)

Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), sign in
with an account that has Compute Admin on the bootcamp project, and select it:

```bash
gcloud auth login
gcloud config set project <PROJECT_ID>
gcloud services enable compute.googleapis.com
```

Day 7 needs one L4 GPU of quota per VM. Check it well before the cohort; see the
[README](README.md#gcp-vms-days-2-and-7).

### 0.4 Variant: a coding agent runs the GCP setup

A coding agent (Claude Code, locally or on the web) can run `deploy_gcp.py` for
you. It cannot complete `gcloud auth login` in a browser, so it signs in as a
**service account** instead.

**1. Create the service account** (once, as a project owner). Use a project
dedicated to the bootcamp: the key can create and delete any VM in the project.

```bash
gcloud iam service-accounts create aisb-deployer --display-name="AISB deploy agent"
gcloud projects add-iam-policy-binding <PROJECT_ID> \
    --member="serviceAccount:aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com" \
    --role="roles/compute.admin"
gcloud iam service-accounts keys create aisb-deployer-key.json \
    --iam-account="aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com"
```

If the last command fails with `iam.disableServiceAccountKeyCreation`, your
organization forbids keys; an organization admin has to allow an exception for
this project. Keep the key file out of the repo and never paste it into a chat.

**2. Give the agent its secrets** as environment variables, not files in the repo:

| Variable | Value | Needed for |
| --- | --- | --- |
| `GCP_SA_KEY_JSON` | the whole contents of `aisb-deployer-key.json` | everything |
| `OPENROUTER_API_KEY` | the bootcamp's OpenRouter key | `create --day 2` |
| `AISB_GIT_PRIVATE_KEY` | the participants' GitHub deploy key (private half) | pushing answers |

- **Claude Code on the web:** cloud environment menu in the session's title bar →
  Edit → environment variables. A new session picks them up. Anyone who uses that
  environment can read them, so keep it a personal environment.
- **A local agent:** export them in the shell that starts the agent.

For `--ssh-key`, the agent only needs the public key: give it a path like
`~/.ssh/aisb_key` where only `aisb_key.pub` exists (the public key is not secret).
For participants to push their answers, it also needs the private deploy key for
`--git-private-key`. Pass it as a third variable, `AISB_GIT_PRIVATE_KEY`, which
the agent writes to a file with mode 600 before running `create`. `test` needs
the private key and outbound SSH, which cloud sandboxes often block, so run
`test` from your laptop.

**3. The agent signs in once per machine.** gcloud stores the credential in
`~/.config/gcloud`, so later commands on the same machine stay signed in:

```bash
printf '%s' "$GCP_SA_KEY_JSON" > /tmp/aisb-sa.json && chmod 600 /tmp/aisb-sa.json
gcloud auth activate-service-account --key-file=/tmp/aisb-sa.json
gcloud config set project <PROJECT_ID>
rm /tmp/aisb-sa.json
```

Claude Code's cloud containers set `CLOUDSDK_AUTH_ACCESS_TOKEN` to a placeholder,
which overrides any other gcloud credential. Agents usually start each command in
a fresh shell, so clearing it once does not last: there, prefix every
`deploy_gcp.py` command with `env -u CLOUDSDK_AUTH_ACCESS_TOKEN`. If the
environment restricts network access, allow `compute.googleapis.com` and
`oauth2.googleapis.com`.

**4. Ask the agent for the deployment.** For example:

> Read `instructor_setup/README.md`, then use `instructor_setup/deploy_gcp.py` to
> create 12 Day 2 VMs on the `main` branch. Show me the plan and wait for my go
> before running anything billable. Run `create` with `--no-wait`, then check
> `status` every few minutes until every VM is ready or failed. For a failed VM,
> show me its `logs` before replacing it. Finish with the `status` table.

Two things the agent must do differently from a person:

- **Pass `--yes`.** `create`, `replace`, and `delete` ask for confirmation on the
  terminal, which an agent cannot answer. Have it confirm with you in the chat
  first, then run the command with `--yes`.
- **Use `--no-wait`, then poll `status`.** `create` otherwise waits up to 45
  minutes, longer than most agents let one command run.

**5. Clean up after the cohort.** Have the agent run `delete --all`, then revoke
the key and remove the environment variables:

```bash
gcloud iam service-accounts keys list \
    --iam-account="aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com"
gcloud iam service-accounts keys delete <KEY_ID> \
    --iam-account="aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com"
```

---

## 1. Day 1 — RunPod (API-only)

### Deploy

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 1 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Verify

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 1 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --openrouter-key sk-or-v1-xxx
```

### List pods and hand out connection info

```bash
python instructor_setup/deploy_runpod.py --list --ssh-key ~/.ssh/aisb_key
```

---

## 2. Day 2 — GCP VMs

Day 2 runs ControlArena evaluations in Docker sandboxes, which a RunPod pod cannot
host, so each pair gets a GCP VM.

### Deploy (Docker, repo, `.venv-day2`, `.env`; ~10 minutes)

```bash
python instructor_setup/deploy_gcp.py create --day 2 --count 12 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

`--git-private-key` lets participants push their answers, exactly as on the RunPod
days. Every VM deletes itself after 5 days of running if nobody deletes it.

The OpenRouter key comes from `--openrouter-key`, `$OPENROUTER_API_KEY`, or the
repo-root `.env`. `create` waits until every VM is ready, then prints the table.

### Verify (runs every section to completion, ~1 hour)

Run once before a cohort, or after changing a Day 2 solution file. One VM is
enough: every VM already checked its own install during setup.

```bash
python instructor_setup/deploy_gcp.py test aisb-day2-01 --ssh-key ~/.ssh/aisb_key
```

### Hand out connection info

```bash
python instructor_setup/deploy_gcp.py status --day 2 --ssh-key ~/.ssh/aisb_key
```

Participants use the Day 0 SSH config with the VM's IP, `User participant`, and
`Port 22`.

---

## 3. Day 3 — RunPod (GPU)

### Deploy

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 3 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

Omitting `--day` (or passing `--day 3`) triggers the full GPU setup profile:
pinned deps, GPU check, model downloads. This takes several minutes per pod.

### Verify (single pod)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 3 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --pod <POD_ID> \
    --skip 3.3.5
```

### Verify (all pods in parallel)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 3 --parallel \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --skip 3.3.5
```

---

## 4. Day 5 — RunPod (GPU)

Re-use the GPU fleet from Day 3 or deploy a fresh one. Day 5 has long-running
fine-tuning sections; raise `--section-timeout` accordingly.

### Deploy (if needed)

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 5 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Verify (all pods, skipping 5.4)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 5 --parallel \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --hf-token hf_xxx \
    --section-timeout 5400 \
    --skip 5.4
```

### Verify (single pod)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 5 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --hf-token hf_xxx \
    --section-timeout 5400 \
    --skip 5.4 \
    --pod <POD_ID>
```

---

## 5. Day 6 — RunPod (GPU)

### Deploy (if needed)

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 6 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Verify

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 6 --parallel \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

---

## 6. Day 7 — GCP VMs (GPU)

The NVIDIAScape lab escapes from a GPU container to its host, so each pair gets a
GPU VM with the deliberately vulnerable stack from
`7.3-nvidia-container-toolkit/module1/setup.txt` (`7.2-…` on `main`).

### Deploy (~15 minutes, including a reboot for the driver)

```bash
python instructor_setup/deploy_gcp.py create --day 7 --count 12 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

A VM only reports `ready` after the reference exploit has escaped to its host;
the script then removes that build so participants start from scratch. If the
zone is out of L4 GPUs, retry with `--zone us-central1-b` (or another zone).

### Hand out connection info

```bash
python instructor_setup/deploy_gcp.py status --day 7 --ssh-key ~/.ssh/aisb_key
```

Delete the VMs as soon as the lab ends: they are vulnerable by design.

---

## 7. Common operations

### Re-provision pods after an interrupted deploy

Don't re-run `--count` — that creates a second fleet. Provision the existing
pods instead:

```bash
python instructor_setup/deploy_runpod.py \
    --provision --day <N> \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

Or target specific pods:

```bash
python instructor_setup/deploy_runpod.py \
    --provision --day <N> \
    --pod <POD_ID> --pod <POD_ID> \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Replace a pod on a maintenance host

```bash
python instructor_setup/deploy_runpod.py --stop <POD_ID>
python instructor_setup/deploy_runpod.py \
    --count 1 --name aisb-bootcamp-<NN> --day <N> \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Replace a broken GCP VM (Days 2 and 7)

```bash
python instructor_setup/deploy_gcp.py logs aisb-day2-03      # why it failed
python instructor_setup/deploy_gcp.py replace aisb-day2-03   # new VM first, then deletes the old
```

### Tear down everything

```bash
# RunPod
python instructor_setup/deploy_runpod.py --stop-all
python instructor_setup/deploy_runpod.py --list   # verify nothing left

# GCP (Days 2 and 7)
python instructor_setup/deploy_gcp.py delete --all
python instructor_setup/deploy_gcp.py status      # verify nothing left

# Revoke the GitHub deploy key
```

---

## Quick-reference: flag cheat sheet

| Flag | Purpose |
| --- | --- |
| `--count N` | Create N new pods |
| `--day N` | Setup profile (1/2 = lightweight API-only; 3+ = full GPU) |
| `--ssh-key` | Private key for SSH access to pods/VMs |
| `--git-private-key` | Private key installed on pods to clone the repo |
| `--list` | List running pods with connection info |
| `--provision` | Re-provision existing pods (idempotent) |
| `--pod <ID>` | Target a specific pod (repeatable) |
| `--test-solutions` | Run reference solutions and report pass/fail |
| `--parallel` / `--no-parallel` | Run test pods concurrently or sequentially |
| `--skip <ID>` | Skip a section or exercise (e.g. `--skip 3.3.5`) |
| `--section-timeout N` | Per-section timeout in seconds (default 1800) |
| `--openrouter-key` | OpenRouter API key for API-only days |
| `--hf-token` | HuggingFace token for gated models |
| `--remain` | Keep generated answer files for debugging |
| `--stop <ID>` | Terminate one pod |
| `--stop-all` | Terminate all bootcamp pods |
| `--detail` | (Day 2 only) Full run instead of smoke test |
