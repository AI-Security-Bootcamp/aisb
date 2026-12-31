# Bootcamp pod provisioning

Instructor workflow for provisioning RunPod pods for the bootcamp. Day 2 runs
on GCP VMs instead; see [GCP VMs (Day 2)](#gcp-vms-day-2).

For Day 6.1's dedicated H200/PicoScope machines, use the
[power-capture host setup guide](power_capture_setup.md), including SSH/Tailscale,
Slurm, probe validation, and the waveform/Perfetto viewer.

| File | Lives in | Runs on | Purpose |
| --- | --- | --- | --- |
| `deploy_runpod.py` | `instructor_setup/` | your laptop | Create, provision, list, test, and terminate pods |
| `setup_pod.sh` | `3.1-tokenization/setup/` | the pod | Full (GPU-day) setup: pinned deps, GPU check, model pre-download |
| `download_models.py` | `3.1-tokenization/setup/` | the pod | Fetch every tokenizer and model the exercises load |
| `run_exercise.sh` | `3.1-tokenization/setup/` | the pod, by participants | `setup` re-runs provisioning after a failure |
| `install_vscode_extensions.sh` | `aisb_utils/` | the pod or VM | Pre-install the VS Code *server* extensions (Python, Pylance, Jupyter) so Remote-SSH works on first connect |
| `deploy_gcp.py` | `instructor_setup/` | your laptop | Create, check, replace, test, and delete the Day 2 GCP VMs |
| `telemetry.py` | `instructor_setup/` | your laptop | Copy AISB Workspace's event logs from the machines; write the daily report and the live board |
| `gcp_vm_setup.sh` | `instructor_setup/` | each GCP VM, at boot | Everything a Day 2 VM needs; reports progress back to `deploy_gcp.py` |

See [3.1-tokenization/setup/README.md](../3.1-tokenization/setup/README.md) for how the
pod-side scripts fit together and which invariants they depend on.

The pod-side scripts are committed, because the pods reach them through their clone
at `/workspace/aisb/3.1-tokenization/setup`. `deploy_runpod.py` sits in the repo-root
`instructor_setup/` folder, which is gitignored, so a fresh clone will not contain it —
get it from another instructor before provisioning. Credentials stay out of the repo
through the SSH-key and `.env` rules in `.gitignore`.

Nothing is uploaded to the pods over SSH: they get every script from the clone. An
edit to `setup_pod.sh`, `download_models.py`, `requirements*.txt`, or any solution
file must be **pushed** before the next deploy, provision, or `--test-solutions` run
picks it up (the clone step pulls on a pod that already has the repo).

## Prerequisites

- `RUNPOD_API_KEY` set in the repo-root `.env` file (or exported in the shell).
- An SSH key pair used for participant access *and* for cloning the repo onto each pod.
- `OPENROUTER_API_KEY` (in `.env` or passed with `--openrouter-key`) if you want to
  run `--test-solutions` for the API-only days.

The bootcamp repo is **private**, so each pod clones it over SSH and needs a key:
`--git-private-key` installs one at `~/.ssh/id_github` on the pod and binds it to
`github.com`. Register its public half as a GitHub **deploy key** (repo → *Settings* →
*Deploy keys*, *Allow write access* unchecked).

The examples below use one key for both roles (`--ssh-key` for your own access,
`--git-private-key` for the clone), which is the simplest setup. Note the tradeoff:
participants have root on their pods, so assume they can read the deploy key —
keep it read-only and revoke it from GitHub once the session ends. Use two separate
keys if that matters for a given cohort.

### Generating the key

Use `-N ""` (no passphrase) — this script drives the pods non-interactively, so a
passphrase would hang provisioning.

```bash
ssh-keygen -t ed25519 -C "aisb-participant" -f ~/.ssh/aisb_key -N ""
```

Then add `~/.ssh/aisb_key.pub` to the repo's deploy keys. `--ssh-key` injects the
public half into every pod at creation time as `PUBLIC_KEY`.

## 1. Create pods in bulk

`--count` creates N pods, all sharing the same injected public key. Each pod then
clones the repo into `/workspace/aisb` and is set up according to `--day`.

**Day 1 (API-only):**

```bash
python instructor_setup/deploy_runpod.py --count 12 --day 1 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

**Days 3+ (GPU):** omit `--day` to get the full `setup_pod.sh` profile.

```bash
python instructor_setup/deploy_runpod.py --count 12 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

`--ssh-key` is what lets the script reach the pod at all; without it, pods are
created but arrive empty. `--git-private-key` is what lets the pod clone the repo;
without it, pods are created and listed but never cloned or set up.

### Setup profiles (`--day`)

`--day` at creation/provision time selects how much gets installed:

| Request | Profile | Installs | Time |
| --- | --- | --- | --- |
| `--day 1` | lightweight | `1.1-llm-internals/requirements.txt` + notebook tooling | ~1 min/pod |
| no `--day`, `--all`, `--day 3`+, or several days | full `setup_pod.sh` | Day 3 pinned deps, GPU check, model cache | several min/pod |

Steps the deploy adds for a specific day run only when that day is selected: `--day 5`,
several days including 5, `--all`, or no `--day`. These are:

- the model pre-fetch and offline check (`DAY_MODELS`, below), for Day 3 and Day 5, so a
  `--day 4` fleet skips them and a `--day 5` fleet fetches only Day 5's;
- for a single `--day 4` or `--day 5`: that day's `requirements.txt`
  (`GPU_DAY_REQUIREMENTS`), then an import check that fails the pod if a package the
  exercises import is missing (`GPU_DAY_IMPORT_CHECK`).

So a fleet set up with no `--day`, `--all` or several days has the Day 5 models selected
but not Day 5's packages, and its check reports
`not cached: 5.4:nota-ai/bk-sdm-v2-tiny (diffusers not installed)`. Setting it up the same
way again does not change that: set up Day 5 pods with a single `--day 5` (on an existing
pod, `--provision --pod <pod_id> --day 5`).

The steps for every day (SSH environment, default interpreter, extension retry) always run.
`setup_pod.sh` itself comes from `main` and still downloads its model cache on every GPU
profile.

With more than one pod, each pod's output goes to its own log file, listed at the
start of each phase; the tail of a failing pod's log is printed when it finishes. Pass
`--no-parallel` for one pod at a time with live output. Pods are still created one at
a time.

The lightweight profile skips the GPU check and the model downloads, and invokes
`install_vscode_extensions.sh` itself (on the full path `setup_pod.sh` does that).
That script exits 0 even when an install fails, so after either profile the deploy
checks that every extension is present and re-runs it, up to three times, while any
is missing.

**Day 2 does not run on pods**: its ControlArena sandboxes need Docker, which a pod
(itself a container) cannot run. `--day 2` is refused; use `deploy_gcp.py --day 2`
([GCP VMs](#gcp-vms-day-2)).

### Resuming an interrupted deploy

Pod creation and provisioning are separate phases: `--count N` creates all N pods
first, then clones onto each (phase 1), then runs setup on each (phase 2). If a later
phase is interrupted — a transient RunPod API error, a Ctrl-C, a pod whose sshd is not
up in time — the pods still exist. **Do not re-run the plain deploy command**; that
creates a second fleet. Provision the existing pods instead:

```bash
# Finish every bootcamp pod that exists (idempotent: clones pull, setup re-runs)
python instructor_setup/deploy_runpod.py --provision --day 1 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key

# Or just the ones that were skipped
python instructor_setup/deploy_runpod.py --provision --day 1 \
    --pod <pod_id> --pod <pod_id> \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

`--provision` honors the same `--day` profiles, so it is also how you re-point an
existing fleet at a different day. When a run leaves pods unprovisioned it prints the
exact `--provision` command to resume them.

### Host maintenance

RunPod schedules maintenance on *physical hosts*, and the console then shows a
"down for maintenance" banner on every pod running there — the pod itself is
healthy until the window opens, at which point the host goes down and takes the
pod with it.

`--list` flags any affected pod:

```
  *** MAINTENANCE: host down 2026-08-05T14:00:00.000Z -> 2026-08-06T18:00:00.000Z
```

Pod creation checks this automatically: a pod that lands on a flagged host is
terminated and creation retried on a different GPU type. This matters because
RunPod schedules onto whichever machine has free capacity, and a machine being
drained for maintenance has plenty — so a naive retry lands straight back on the
host you are trying to escape. Different GPU models live on different machines,
so changing the requested type is what actually moves you. Pass
`--allow-maintenance-host` to accept a flagged pod anyway (it is created with a
warning).

New pods continue the fleet's numbering: with `aisb-bootcamp-01` through `-10`
running, `--count 2` creates `-11` and `-12`. Numbering starts after the highest
number in use, so a gap left by a terminated pod is not refilled. The highest
number itself is: terminate `-12` and the next new pod is `-12` again, so update
the handout when you replace the last pod.
Pass `--name` to override the numbering (for instance to reuse the name of a pod
you just replaced); it is refused while a pod of that name still exists, because
RunPod would happily create a second one.

To replace a pod already caught in a window, terminate it and create a
replacement under the same name:

```bash
python instructor_setup/deploy_runpod.py --stop <pod_id>
python instructor_setup/deploy_runpod.py --count 1 --name aisb-bootcamp-<NN> --day 1 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key
```

If a pod's SSH never comes up, check its `--list` entry for an `SSH:` line. A pod
with **no** `SSH:` line was never given a public port-22 mapping, so no amount of
waiting will help — terminate it and create a replacement the same way.

List pods (with SSH/Jupyter connection strings) at any time:

```bash
python instructor_setup/deploy_runpod.py --list --ssh-key ~/.ssh/aisb_key
```

Each pod has its own Jupyter password, printed during provisioning and saved on the
pod in `/workspace/jupyter-password.txt` for participants to read over SSH.

### Checking the pods (`--check`)

Provisioning ends by checking every pod it set up, from a fresh SSH session, the way a
participant will meet it, and prints the pod table with a `STATUS` column. A pod is
`ready` when the GPU is visible to torch, the VS Code server extensions and default
interpreter are in place, `HF_HOME` is set in SSH sessions, and every model of the
selected days (Day 3 and Day 5 have them) loads with downloads switched off. Otherwise the column names what is
wrong.

Run the same check on an existing fleet at any time; it changes nothing on the pods:

```bash
python instructor_setup/deploy_runpod.py --check --ssh-key ~/.ssh/aisb_key
python instructor_setup/deploy_runpod.py --check --pod <pod_id> --ssh-key ~/.ssh/aisb_key
```

It takes a minute or two for a whole fleet (the pods are checked in parallel) and exits
1 if any pod is not ready; `--provision --pod <pod_id>` then re-runs setup on it. Pass
the fleet's `--day` so the check matches its setup: `--day 1` for an API-only fleet,
which has no GPU or models to check, `--day 4` for a GPU fleet without models, and
`--day 5` for one with only the Day 5 models. With no `--day` it checks everything.

The model check loads each model into CPU memory in turn (Qwen3-4B in bf16 is about
8 GB) and opens a CUDA context. That is harmless on an idle pod, but on a pod where a
participant is mid-exercise it competes for memory, so check a live cohort between
sessions. Stopping a pod wipes its container disk, which holds `/etc/environment`, the
VS Code server and `/tmp/cache-tokenizer`; `--check` shows that, and `--provision --pod`
restores it.

Hand out the shared private key (`aisb_key`) to every student, then assign each
student a pod IP + port from the `--list` output.

## 2. Pre-download models (GPU days only)

The full setup profile already runs `download_models.py` (Day 3's models), and the
deploy then fetches anything in `DAY_MODELS` (in `deploy_runpod.py`) for the selected
days that it missed. Its tables (`DAY3_MODELS`, `DAY5_MODELS`) list every model those
days' exercises load, with the `cache_dir` each one passes, so they catch a model that is
cached but not where an exercise looks for it; keep them in step with the exercises. Run `download_models.py` by hand only to top up a pod's cache after adding
a model — the API-only days need nothing here:

```bash
ssh root@<ip> -p <port> -i ~/.ssh/aisb_key \
    -o StrictHostKeyChecking=no -o PasswordAuthentication=no -o IdentitiesOnly=yes \
    python /workspace/aisb/3.1-tokenization/setup/download_models.py
```

The `--list` output above gives you the exact `ssh ...` prefix for each pod.

## 3. Verify the content still runs (`--test-solutions`)

Once the fleet is provisioned, check that the exercises actually execute on the
pods participants will get — real GPU, real installed dependencies:

```bash
# Day 1 (API-only), on every bootcamp pod
python instructor_setup/deploy_runpod.py --test-solutions --day 1 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key \
    --openrouter-key sk-or-v1-xxx

# Every 3.x section, on every bootcamp pod
python instructor_setup/deploy_runpod.py --test-solutions --day 3 --ssh-key ~/.ssh/aisb_key

# Every section in the repo, on one pod
python instructor_setup/deploy_runpod.py --test-solutions --all --pod <pod_id> \
    --ssh-key ~/.ssh/aisb_key
```

Exactly one of `--day N` (repeatable) or `--all` is required.

`--openrouter-key` is needed for the API-only Day 1, whose exercises call
OpenRouter. It falls back to the `OPENROUTER_API_KEY` env var. The script writes a
temporary `/workspace/aisb/.env` holding the key on the pod for the run and deletes it
afterwards in a `finally`, so it does not outlive the test even if the run fails or
times out.

For a single API-only day, `--test-solutions` also installs that day's lightweight
dependencies first, so it works on any cloned pod regardless of how it was
provisioned. GPU days (3+) assume the pod already went through the full setup.
`--git-private-key` is not used by this path (the repo is already cloned); passing it
is harmless.

For each section this runs `aisb_utils/test_solutions.py` on the pod, which:

1. generates `sectionN_answers.py` from `sectionN_solution.py` with every
   `if "SOLUTION":` branch filled in and the `test_*` calls left in place;
2. executes it with the section folder as the working directory;
3. **deletes the answers file immediately**, pass or fail.

Step 3 matters: that file contains every answer for the section, and it runs on
participant pods. It is removed in a `finally` block, a stale-file sweep cleans
up after a hard kill, and `*_answers.py` is gitignored.

Pass `--remain` when running the script directly to keep the generated files, so
a failing section can be edited and re-run by hand. The next run sweeps them
away. Don't leave them sitting on a pod participants can reach.

Output streams live, and each pod ends with a per-section PASS/FAIL table plus
the tail of every failing traceback. The command exits non-zero if any pod had
any section fail. Pods run one at a time so the output stays attributable.

You can also run it directly on a pod, or locally for the API-only sections:

```bash
python aisb_utils/test_solutions.py --day 1
python aisb_utils/test_solutions.py --all --list     # dry run: list what would run
python aisb_utils/test_solutions.py --day 1 --remain # keep the files to debug
```

## 4. Deprovision

After the session, terminate all bootcamp pods in one go:

```bash
python instructor_setup/deploy_runpod.py --stop-all
```

Verify nothing is left running:

```bash
python instructor_setup/deploy_runpod.py --list
```

## GCP VMs (Day 2)

Day 2 cannot run in a RunPod pod, because a pod is itself a container and Day 2
runs ControlArena's Docker sandboxes. `deploy_gcp.py` gives each pair its own VM,
which sets itself up at boot from `gcp_vm_setup.sh` and reports its progress back.

| | Day 2 |
| --- | --- |
| VM | `e2-standard-4`, Ubuntu 24.04 |
| Gets | Docker, `.venv-day2` (preselected in VS Code and AISB Workspace), `~/aisb/.env`, the pre-fetched sandbox image and APPS dataset, and [AISB Workspace](#aisb-workspace) on branches that use it |

Participants log in with the shared key as `root`, the same user as on the RunPod
days, and work in `~/aisb`. With `--git-private-key` they push their answers as on
the RunPod days. Every VM deletes itself after 5 days of running, in case nobody deletes it.

VMs go to Oregon (`us-west1`) by default, close to the SF venue. **For London,
add `--zone europe-west2-b,europe-west2-a`** to every `create`. A zone can run
out of a machine type, so `create` and `replace` try the listed zones in turn.

### Prerequisites

- The [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), signed in with
  **Compute Admin** on the project (see [setup guide §0.3](setup_guide.md#03-gcp-project-day-2);
  §0.4 covers a coding agent with a service account instead).
- **Quota in the region you use** (`us-west1` for SF, `europe-west2` for London), set
  in *IAM & Admin → Quotas*. For 12 pairs plus 2 spare VMs, request at least:

  | Quota | Day 2 | Scope |
  | --- | --- | --- |
  | `CPUS` | 64 | region |
  | `IN_USE_ADDRESSES` | 16 | region |
  | `SSD_TOTAL_GB` | 800 | region |
  | `CPUS_ALL_REGIONS` | 64 | project |

  New projects start far lower (e.g. 32 vCPUs project-wide, 8 IPs), so request
  early.
- An OpenRouter key: `--openrouter-key`, `$OPENROUTER_API_KEY`, or the
  repo-root `.env`.

### Lifecycle

```bash
# Create one VM per pair and wait until every one is ready
python instructor_setup/deploy_gcp.py create --day 2 --count 10 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key

# Setup progress, IPs, and the SSH line to hand each pair
python instructor_setup/deploy_gcp.py status --ssh-key ~/.ssh/aisb_key

# Run every reference solution on one VM (about an hour)
python instructor_setup/deploy_gcp.py test aisb-day2-01 --ssh-key ~/.ssh/aisb_key

# After the session
python instructor_setup/deploy_gcp.py delete --day 2
```

New VMs continue the day's numbering. Ctrl-C while waiting leaves the VMs setting
up; `status --wait` resumes. VMs clone the latest `main` at boot and install the
Python packages that checkout pins. `--branch` tries a content branch before it is
merged; it never takes `aisb-instructor`, which holds this tooling but not the
current exercises. Participants copy their Day 0 SSH config entry and change the
IP and `Port 22`; `status` prints the line to hand out.

A VM that cloned another branch (for example one created before `create` refused
`aisb-instructor`) can be moved to `main` in place, as `root` on the VM:

```bash
cd ~/aisb && git switch main && git pull && .venv-day2/bin/pip install -r requirements-control-arena.txt
```

### AISB Workspace

[AISB Workspace](https://github.com/AI-Security-Bootcamp/aisb-workspace) is the browser
interface for the labs, with a built-in assistant. Only content branches that use it
ship `aisb_utils/install_workspace.sh`; on those, the VM setup runs that script and
participants get an `aisb-workspace` command (`WORKSPACE.md` on such a branch explains
how to use it). On any other branch nothing changes.

The Workspace repository is private, so tell the VMs where to get it:

```bash
# Build a wheel once, in a checkout of aisb-workspace, and host it at an https URL
# the VMs can download without signing in (for example a signed Cloud Storage URL)
scripts/build.sh        # writes dist/aisb_workspace-<version>-py3-none-any.whl

python instructor_setup/deploy_gcp.py create --day 2 --count 10 --branch aisb-workspace \
    --ssh-key ~/.ssh/aisb_key --workspace-wheel https://.../aisb_workspace-0.1.0-py3-none-any.whl
```

Without `--workspace-wheel` the VM clones and builds the repository itself
(`--workspace-ref` picks the branch or tag), which only works when the VM's git key
can read `aisb-workspace`; a GitHub deploy key is tied to one repository, so the
course repo's deploy key cannot. Both flags default to `$AISB_WORKSPACE_WHEEL` and
`$AISB_WORKSPACE_REF`, which `deploy_runpod.py` also passes on to its pods.

Workspace's assistant uses an OpenRouter key. A Day 2 VM's installer takes the key the
VM already has; `deploy_runpod.py` passes one to the pods' installer when it finds one
(`--openrouter-key`, `$OPENROUTER_API_KEY` or the repo-root `.env`), over SSH's standard
input rather than a command line. Either way the key stays on the machine, in
`~/.config/aisb-workspace/assistant.env`, so cap its spending on OpenRouter. It is not
written to the pod's repository `.env`: participants still create that for the labs.
Without a key the assistant needs a Claude Code login on the machine.

The step never blocks the setup: if it fails, the log shows a `WARNING` and the VM is
still `ready`. `deploy_gcp.py status` then adds a WORKSPACE column (`installed` or
`failed`) and names the VMs without it; a parallel `deploy_runpod.py` setup names the
pods whose log has the warning. To install or update Workspace on a running machine:

```bash
AISB_WORKSPACE_WHEEL=https://.../aisb_workspace-0.1.0-py3-none-any.whl bash ~/aisb/aisb_utils/install_workspace.sh
```

Workspace listens on the VM's localhost only, and participants reach it through
their SSH connection (VS Code forwards the port by itself), so the network rules
stay as they are. The assistant bills the VM's OpenRouter key and has no spending
limit of its own; cap it on the key.

### When a VM fails or breaks

```bash
python instructor_setup/deploy_gcp.py logs aisb-day2-03      # setup log, no SSH needed
python instructor_setup/deploy_gcp.py replace aisb-day2-03   # fresh VM, same settings
```

`replace` creates the new VM (next number, new IP) and deletes the old one only once
the new one is ready.

### Security notes

- **The VMs hold no GCP credentials**, because participants are root on them.
- **The network only allows SSH in.** Restrict it to the venue with
  `--ssh-source-ranges 203.0.113.0/24`.
- **Every participant can read both shared keys** and reach every VM, as on the RunPod
  days. Revoke the deploy key on GitHub after the cohort.

### Tear down

```bash
python instructor_setup/deploy_gcp.py delete --all   # every bootcamp VM, plus the network
python instructor_setup/deploy_gcp.py status         # verify nothing is left
```

## Telemetry: where participants get stuck

AISB Workspace keeps an event log on every machine it runs on
(`~/.local/state/aisb-workspace/events.jsonl`, per system user). It records runs with their
test results and error types by exercise, edits, solutions and hints used, participants'
prompts to the assistant and what its answers cost, and Python, assistant and Workspace
failures. It does not record code, outputs or the terminal, and sends nothing anywhere: the
event list is the Workspace repository's `docs/TELEMETRY.md`. A participant can turn it off
with `telemetry = false` in `~/.config/aisb-workspace/config.toml`.

`telemetry.py` copies the logs over SSH (only what is new since the last copy) and builds
two pages. Everything goes to `~/aisb-telemetry/` (`--data` to change it), outside the
repository, since the logs hold participants' prompts.

```bash
# During the day: copy every 3 minutes and keep the live board and today's report current.
# Open ~/aisb-telemetry/live.html; it reloads itself every minute.
python instructor_setup/telemetry.py live --gcp --ssh-key ~/.ssh/aisb_key     # Day 2 VMs
python instructor_setup/telemetry.py live --runpod --ssh-key ~/.ssh/aisb_key  # RunPod pods

# Or once, then a report for any day collected (or --all).
python instructor_setup/telemetry.py collect --gcp --ssh-key ~/.ssh/aisb_key
python instructor_setup/telemetry.py report --date 2026-12-14
```

`--runpod` takes the pods whose names start with `aisb-bootcamp`, as `deploy_runpod.py` does.
`--host user@host[:port]` (repeatable) adds any other machine, such as the power-capture
hosts; it is named by its host and port (`1.2.3.4-2222`), so pods behind one address stay
apart. `--host local` reads this computer's own log. `live` lists the machines again before
each copy, and keeps the last list if gcloud or RunPod cannot be reached.

A machine's logs are kept under its name, and both pages show its address as last
collected (the VM's IP, or the pod's IP and port) next to it. Addresses are only shown, not
used to tell machines apart: they are reused, and a stopped VM gets a new one when it
starts. A machine that reuses an earlier one's name (the next cohort's `aisb-day2-1`, say)
does not inherit its progress: a log is read from its start whenever its first line is not
the one seen before. Output from a machine that is not what the collector expects (a login
script that prints, for one) counts as that machine not reached, and the others are still
collected.

- **The live board** has one row per seat (a machine, user and repository), stuck seats
  first: the exercise it is on, its active time there against the median of everyone who
  worked on it, its last test result, and flags:
  - red: a test failing 3+ times in a row for 15+ minutes (with its assertion message),
    even if other tests of the same cell pass; Python down; the assistant or Workspace
    failing in the last 15 minutes;
  - amber: twice the median time on the exercise, and over 20 minutes;
  - grey: page open but nothing done for 30+ minutes.
- **The daily report** has, per exercise: seats, median and 90th-percentile active
  minutes, how many finished (the latest result of every test seen in the exercise
  passed), the tests that failed most with their assertion messages, errors (missing
  modules by name), solutions viewed and applied, hints opened, and every prompt to the
  assistant (one sent with no cell focused goes to the exercise the seat was last on, and
  so does its cost). Then a row per seat, and the problems of the day with Workspace's
  tracebacks.

Active time counts the pauses under 5 minutes between a seat's actions, so lectures and
lunch are left out; a run counts from when it started (up to an hour), since waiting for it
is work too. Machines that could not be reached are listed at the bottom of both pages.
The logs are written by participants' machines and are treated as untrusted: the pages
escape everything taken from them, and lines that are not well-formed events are skipped.

Tests: `python -m pytest instructor_setup/test_telemetry.py`.
