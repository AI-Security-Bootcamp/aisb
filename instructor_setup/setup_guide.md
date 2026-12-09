# Instructor Setup Guide

Step-by-step checklist for provisioning the bootcamp infrastructure. Each day
uses a different compute backend; the table below summarises which script drives
which day.

| Day | Sections | Backend | Script |
| --- | --- | --- | --- |
| 1 | 1.1 – 1.5 | RunPod (API-only, lightweight) | `deploy_runpod.py` |
| 2 | 2.1 – 2.4 | GCP VMs (CPU, Docker) | `deploy_gcp.py --day 2` |
| 3 | 3.1 – 3.5 | RunPod (GPU) | `deploy_runpod.py` |
| 4 | 4.1 – 4.4 | RunPod (GPU) | `deploy_runpod.py` |
| 5 | 5.1 – 5.4 | RunPod (GPU) | `deploy_runpod.py` |
| 6 | 6.1 – 6.2 | 6.1: the bootcamp's GPU lab servers; 6.2: RunPod | see [Day 6](#6-day-6--lab-servers-and-runpod) |
| 7 | 7.1 – 7.3 | 7.2: GCP VMs (GPU, vulnerable stack); 7.3: RunPod | `deploy_gcp.py --day 7` |

> **Day 2 never runs on pods:** its sandboxes need Docker, so `deploy_runpod.py`
> refuses `--day 2`. Use `deploy_gcp.py --day 2`.

---

## 0. Prerequisites

### 0.1 API keys

Create a `.env` file in the repo root (it is gitignored):

```
OPENROUTER_API_KEY=sk-or-v1-...
RUNPOD_API_KEY=...
LAMBDA_API_KEY=...          # only if using Lambda Cloud
HF_TOKEN=hf_...             # needed for Day 4 gated models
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

Request quota in the cohort's region (`us-west1` for SF, `europe-west2` for London)
well before the cohort; the [README](README.md#prerequisites-1) lists the values.

### 0.4 Variant: a coding agent runs the GCP setup

A coding agent (e.g. Claude Code on the web) can run `deploy_gcp.py`. It cannot
sign in through a browser, so it uses a **service account**.

**1. Create the service account and a key** (once, as a project owner):

```bash
gcloud services enable compute.googleapis.com   # Compute Admin cannot enable APIs
gcloud iam service-accounts create aisb-deployer
gcloud projects add-iam-policy-binding <PROJECT_ID> \
    --member="serviceAccount:aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com" \
    --role="roles/compute.admin"
gcloud iam service-accounts keys create aisb-deployer-key.json \
    --iam-account="aisb-deployer@<PROJECT_ID>.iam.gserviceaccount.com"
```

**2. Give the agent its secrets as environment variables** (on the web: the cloud
environment menu → Edit; a new session picks them up). Never paste them into a chat.

| Variable | Value |
| --- | --- |
| `GCP_SA_KEY_JSON` | contents of `aisb-deployer-key.json` |
| `OPENROUTER_API_KEY` | the bootcamp's OpenRouter key (Day 2) |
| `AISB_GIT_PRIVATE_KEY` | the private deploy key, for `--git-private-key` (the agent writes it to a mode-600 file) |

For `--ssh-key`, the public key file `aisb_key.pub` is enough. Run `test` from your
laptop: it needs the private key and outbound SSH.

**3. The agent signs in once:**

```bash
printf '%s' "$GCP_SA_KEY_JSON" > /tmp/aisb-sa.json
gcloud auth activate-service-account --key-file=/tmp/aisb-sa.json
gcloud config set project <PROJECT_ID>
rm /tmp/aisb-sa.json
```

In Claude Code's cloud containers, prefix every `deploy_gcp.py` command with
`env -u CLOUDSDK_AUTH_ACCESS_TOKEN`: the container sets it to a placeholder that
overrides the service account.

**4. Ask for the deployment**, e.g.:

> Use `instructor_setup/deploy_gcp.py` to create 12 Day 2 VMs. Confirm with me
> before anything billable, then run `create --yes --no-wait` and check `status`
> every few minutes until every VM is ready or failed. Finish with the table.

`--yes` is needed because an agent cannot answer the confirmation prompt, and
`--no-wait` because `create` otherwise waits longer than an agent lets one command run.

**5. After the cohort**, have the agent run `delete --all`, then delete the key
(`gcloud iam service-accounts keys list` / `keys delete`) and the environment variables.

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

VMs default to Oregon for SF. **London: add `--zone europe-west2-b,europe-west2-a`.**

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

## 4. Day 4 — RunPod (GPU)

[Re-use the Day 3 fleet](#re-use-a-fleet-for-another-day) with `--day 4`, or
deploy a fresh one. Day 4 has long-running fine-tuning sections; raise
`--section-timeout` accordingly.

### Deploy (if needed)

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 4 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Verify (all pods, skipping 4.4)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 4 --parallel \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --hf-token hf_xxx \
    --section-timeout 5400 \
    --skip 4.4
```

### Verify (single pod)

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 4 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key \
    --hf-token hf_xxx \
    --section-timeout 5400 \
    --skip 4.4 \
    --pod <POD_ID>
```

---

## 5. Day 5 — RunPod (GPU)

[Re-use the Day 4 fleet](#re-use-a-fleet-for-another-day) with `--day 5`, or
deploy a fresh one.

### Deploy (if needed)

```bash
python instructor_setup/deploy_runpod.py \
    --count 12 --day 5 \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

### Verify

```bash
python instructor_setup/deploy_runpod.py \
    --test-solutions --day 5 --parallel \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

---

## 6. Day 6 — lab servers and RunPod

- **6.1 (power side channels)** runs on the bootcamp's own GPU servers with the
  measurement hardware. Follow the
  [H200/PicoScope setup guide](power_capture_setup.md) to restore SSH/Tailscale,
  Slurm, capture validation, and the waveform/Perfetto viewer. Participant-facing
  material is in [Section 6.1](../6.1-side-channel-monitoring/README.md).
- **6.2 (swarm analysis)** only calls an LLM API: re-use the RunPod fleet.

---

## 7. Day 7 — GCP VMs (GPU)

The NVIDIAScape lab escapes from a GPU container to its host, so each pair gets a
GPU VM with the deliberately vulnerable stack from
`7.2-nvidia-container-toolkit/module1/setup.txt`. 7.3 (GPU RowHammer) is a Python
simulator: re-use the RunPod fleet.

### Deploy (~15 minutes, including a reboot for the driver)

```bash
python instructor_setup/deploy_gcp.py create --day 7 --count 12 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

**London: add `--zone europe-west2-b,europe-west2-a`.**

A VM only reports `ready` after the reference exploit has escaped to its host;
the script then removes that build so participants start from scratch. If a
zone is out of L4 GPUs, `create` moves on to the next zone in the list.

### Hand out connection info

```bash
python instructor_setup/deploy_gcp.py status --day 7 --ssh-key ~/.ssh/aisb_key
```

Delete the VMs as soon as the lab ends: they are vulnerable by design.

---

## 8. Common operations

### Re-use a fleet for another day

Runs day `<N>`'s setup on every existing pod, whatever it was set up for
before. `--reset` first clears what the previous day left behind, so a pod can
also go to a different pair: it stops leftover Python processes (they hold GPU
memory), moves uncommitted work to `/workspace/previous-work/` on the pod, and
returns the clone to the latest `main` with no git identity. Commits stay on
their branch and the Hugging Face login is kept.

Run it before the pairs connect: `--reset` stops whatever is running on the pod.

```bash
python instructor_setup/deploy_runpod.py \
    --provision --reset --day <N> \
    --ssh-key ~/.ssh/aisb_key \
    --git-private-key ~/.ssh/aisb_key
```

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

Also for a pod that fails the hardware check (no GPU, a driver problem, or a
disk smaller than requested): setup and `--check` report it, and re-provisioning
cannot fix it.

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
| `--day N` | Setup profile (1 = lightweight API-only; 3+ = full GPU; 2 = refused, use GCP) |
| `--ssh-key` | Private key for SSH access to pods/VMs |
| `--git-private-key` | Private key installed on pods to clone the repo |
| `--list` | List running pods with connection info |
| `--provision` | Re-provision existing pods (idempotent) |
| `--reset` | With `--provision`: stop leftover processes, move uncommitted work aside, return the clone to `main` |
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
