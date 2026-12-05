# Bootcamp pod provisioning

Instructor workflow for provisioning RunPod pods for the bootcamp. Days 2 and 7 run
on GCP VMs instead; see [GCP VMs (Days 2 and 7)](#gcp-vms-days-2-and-7).

| File | Lives in | Runs on | Purpose |
| --- | --- | --- | --- |
| `deploy_runpod.py` | `instructor_setup/` | your laptop | Create, provision, list, test, and terminate pods |
| `setup_pod.sh` | `3.1-tokenization/setup/` | the pod | Full (GPU-day) setup: pinned deps, GPU check, model pre-download |
| `download_models.py` | `3.1-tokenization/setup/` | the pod | Fetch every tokenizer and model the exercises load |
| `run_exercise.sh` | `3.1-tokenization/setup/` | the pod, by participants | `setup` re-runs provisioning after a failure |
| `install_vscode_extensions.sh` | `3.1-tokenization/setup/` | the pod | Pre-install the VS Code *server* extensions (Python, Pylance, Jupyter) so Remote-SSH works on first connect |
| `deploy_gcp.py` | `instructor_setup/` | your laptop | Create, check, replace, test, and delete the Day 2 and Day 7 GCP VMs |
| `gcp_vm_setup.sh` | `instructor_setup/` | each GCP VM, at boot | Everything a Day 2 or Day 7 VM needs; reports progress back to `deploy_gcp.py` |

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

**Days 1 and 2 (API-only):**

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
| `--day 2` | lightweight | `requirements-control-arena.txt` + notebook tooling | ~1 min/pod |
| no `--day`, `--all`, `--day 3`+, or several days | full `setup_pod.sh` | Day 3 pinned deps, GPU check, model cache | several min/pod |

The lightweight profile skips the GPU check and the model downloads, and invokes
`install_vscode_extensions.sh` itself (on the full path `setup_pod.sh` does that).

**Days 1 and 2 must not share a pod.** control-arena's dependency stack conflicts
with the `datasets` pin the Day 1 / Day 3 requirements use, which is why a mixed
request (`--day 1 --day 2`) deliberately falls through to full setup instead of
trying to install both. Deploy a separate fleet, or re-provision between days.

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
running, `--count 2` creates `-11` and `-12`. Numbers freed by a terminated pod
are *not* reused, so a stale handout line can never point at someone else's pod.
Pass `--name` to override the numbering (for instance to reuse the name of a pod
you just replaced).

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

Hand out the shared private key (`aisb_key`) to every student, then assign each
student a pod IP + port from the `--list` output.

## 2. Pre-download models (GPU days only)

The full setup profile already runs `download_models.py`. Run it by hand only to
top up a pod's cache after adding a model — the API-only days need nothing here:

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

`--openrouter-key` is needed for the API-only days (1, 2), whose exercises call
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

## GCP VMs (Days 2 and 7)

Two labs cannot run in a RunPod pod, because a pod is itself a container:

- **Day 2** (AI control): ControlArena executes the agent's code in Docker sandboxes.
- **Day 7** (7.2, NVIDIAScape): participants escape a GPU container to its host,
  which needs a real host with a deliberately vulnerable container stack.

`deploy_gcp.py` gives each pair its own VM. Each VM sets itself up at boot from
`gcp_vm_setup.sh` and reports its progress back, so you never SSH in to provision.

| | Day 2 | Day 7 |
| --- | --- | --- |
| VM | `e2-standard-4`, Ubuntu 24.04 | `g2-standard-4` (1x NVIDIA L4), Ubuntu 22.04 |
| Gets | Docker, `~/aisb`, `.venv-day2`, `~/aisb/.env` with the OpenRouter key | NVIDIA driver, Docker, the vulnerable stack from `module1/setup.txt` |
| Ready means | Docker runs and the Day 2 tests import cleanly | The reference exploit escaped to the host (then its build is removed) |
| Setup time (estimate, not yet measured) | ~10 minutes | ~15 minutes (includes a reboot for the driver) |

Both days: participants log in as `participant` (passwordless sudo, in the `docker`
group) with the shared key, the repo is in `~/aisb`, and the VS Code server
extensions are pre-installed.

**Pushing answers works as on the RunPod days** when you pass `--git-private-key`:
the key is installed as `~/.ssh/id_github` for `github.com` and the repo is cloned
over SSH, so participants' `git push` goes through that deploy key. Without it,
the repo is cloned read-only over HTTPS.

**Every VM deletes itself after 5 days of running**, in case nobody deletes it
(`MAX_RUN_DURATION` in `deploy_gcp.py`). The timer restarts if a VM is stopped and
started again.

### Prerequisites

- The [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), signed in
  (`gcloud auth login`) with **Compute Admin** on the project, and the Compute Engine
  API enabled (`gcloud services enable compute.googleapis.com`).
- A project: `gcloud config set project PROJECT_ID`, or pass `--project` to every command.
  To have a coding agent run the deployment with a service account instead, see
  [setup guide §0.4](setup_guide.md#04-variant-a-coding-agent-runs-the-gcp-setup).
- **Organization policies**, if the project belongs to an organization: VMs need
  external IPs (blocked by `constraints/compute.vmExternalIpAccess`), and an
  enforced OS Login (`constraints/compute.requireOsLogin`) may stop the
  `participant` login. A standalone project for the bootcamp avoids both.
- **Day 7:** quota for one L4 GPU per VM in the region (*IAM & Admin → Quotas*,
  `NVIDIA_L4_GPUS` and `GPUS_ALL_REGIONS`). New projects often start at 0, and
  increases can take a day or two, so request them early.
- **Day 2:** an OpenRouter key, from `--openrouter-key`, `$OPENROUTER_API_KEY`, or
  the repo-root `.env`.
- The shared participant key (see the [setup guide](setup_guide.md#02-ssh-key)).
  `--ssh-key` puts only its public half on the VMs. `--git-private-key` (usually the
  same file) installs the private key for pushing; the deploy key on GitHub must
  allow write access for pushes to work.

### Lifecycle

```bash
# Create one VM per pair and wait until every one is ready
python instructor_setup/deploy_gcp.py create --day 2 --count 10 \
    --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key

# At any time: setup progress, IPs, and the SSH line to hand each pair
python instructor_setup/deploy_gcp.py status --ssh-key ~/.ssh/aisb_key

# Day 2 only: run every reference solution on one VM (about an hour, real API calls)
python instructor_setup/deploy_gcp.py test aisb-day2-01 --ssh-key ~/.ssh/aisb_key

# After the session
python instructor_setup/deploy_gcp.py delete --day 2
```

`create` asks for confirmation (skip it with `--yes`), creates the network on first
use, and continues the day's numbering: with `aisb-day2-01` to `-10` running,
`--count 2` adds `-11` and `-12`. Ctrl-C while waiting only stops the waiting; the
VMs keep setting up, and `status --wait` picks up again. Use `--branch` to try a
content branch before it is merged.

Participants connect as in the [Day 0 guide](../day0-setup/README.md), with
`User participant` and `Port 22` in their SSH config instead of the RunPod values.

### When a VM fails or breaks

```bash
python instructor_setup/deploy_gcp.py logs aisb-day2-03      # setup log, no SSH needed
python instructor_setup/deploy_gcp.py replace aisb-day2-03   # fresh VM, same settings
```

`status` shows where a failed VM stopped (`failed: <step>`). The full log is also
on the VM in `/var/log/aisb-setup.log`. Rebooting a VM re-runs the steps that did
not finish.

`replace` creates the new VM first (the day's next number, e.g. `aisb-day2-13`, with
a new IP) and deletes the old one only once the new one is ready. If creation or
setup fails, the old VM stays, so a pair is never left without one. Add
`--zone` to put the new VM in another zone. Uncommitted work on the old VM is lost
when it is deleted, so have the pair push first if they can.

Common failures:

- **`ZONE_RESOURCE_POOL_EXHAUSTED`** (usually Day 7): the zone is out of L4s. Retry
  with another zone, e.g. `--zone us-central1-b`, `us-east4-a`, or `europe-west4-a`.
- **`Quota ... exceeded`**: raise the quota named in the error, or create fewer VMs.
- **A Day 7 VM got a new IP**: GPU VMs cannot live-migrate, so GCP restarts them for
  host maintenance, and a restart brings a new IP. `status` shows the current one.

### Security notes

- **The VMs hold no GCP credentials** (`--no-service-account`). Participants are root
  on them by design (on Day 7, that is the lab), and root on a VM with the default
  service account could act on the whole project.
- **The bootcamp network only allows SSH in**, and has no rule between VMs. Restrict
  SSH to the venue with `--ssh-source-ranges 203.0.113.0/24` on `create`.
- **The shared key reaches every VM.** Any participant can SSH into another pair's
  VM. That is acceptable for throwaway VMs, but delete them after the session.
- **The git key is readable by every participant** (on disk and in the VM's
  metadata), as on the RunPod days. Anyone holding it can push to the repo as the
  deploy key, so revoke it on GitHub after the cohort.
- **The Day 2 OpenRouter key** is stored in the VM's metadata and in `~/aisb/.env`,
  where participants need it. Deleting the VMs removes both.
- **Containers cannot reach the metadata server**, which holds the OpenRouter and
  git keys: a firewall rule on each VM stops code in Day 2's sandboxes from
  reading them.
- **Day 7 VMs are deliberately vulnerable** (container toolkit 1.17.7, runc 1.1.0,
  automatic upgrades disabled). Delete them as soon as the lab ends.

### Tear down

```bash
python instructor_setup/deploy_gcp.py delete --all   # every bootcamp VM, plus the network
python instructor_setup/deploy_gcp.py status         # verify nothing is left
```

`day2_setup/setup_day2.py` still works for Day 2 VMs created some other way: it
provisions any hosts listed in `day2_setup/instance.txt` over SSH.
