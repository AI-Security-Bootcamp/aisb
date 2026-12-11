# H200 and PicoScope setup for the power side-channel lab

This guide sets up the capture host `amodo-gigabyte-4` and its waveform/Perfetto
viewer for [Section 6.1](../6.1-side-channel-monitoring/README.md). Run workstation
commands locally and server commands as `tenant`; use `sudo` only where shown.

The exercise and capture code participants use is in
`6.1-side-channel-monitoring/` on `main`. The host setup scripts, systemd units,
and diagnostics are in [`power_capture/`](power_capture/) on `aisb-instructor`,
which participant copies leave out. The same folder holds the
[hosted viewer's deployment](power_capture/viewer_hosting/README.md), the
[viewer code conventions](power_capture/viewer_maintenance.md), and the
[attention-ablation capture scripts](power_capture/attention_ablation/README.md)
behind the hosted attention comparison.

## Hardware, access, and expected result

| Component | Configuration |
| --- | --- |
| SSH | `tenant@100.115.194.124`, authorized Ed25519 key, passwordless sudo |
| Tailscale name | `amodo-gigabyte-4.pony-regulus.ts.net` |
| GPU | H200 NVL, 600 W cap, NVIDIA driver 595.112.07 |
| Scope | PicoScope 5464E, analog-only, serial `12844/0006` |
| Native scope SDK | `/opt/picoscope/lib/libpsospa.so`, reported version 1.1.9.6000 |
| Probe | RCP120XS on channel A, **50 mV/A** |
| System | Ubuntu 26.04.1, Python 3.14.4, Slurm 25.11.2 |
| Training environment | Torch 2.9.1+cu128, Transformers 4.55.4 |
| Workload | Cached Qwen3-0.6B, 28 decoder layers, batch 8, sequence length 512 |

The provider supplied the GPU driver, native PicoSDK, Python, and Tailscale.
If those are missing, resolve that prerequisite before following this guide.
Preserve the supplied driver and kernel. **Do not reboot as part of setup**:
these rented hosts have had SSD enumeration problems that needed a
provider-assisted power cycle.

Confirm the probe model and conductor placement physically: each model has its
own scale (the RCP60XS is **100 mV/A**), and `configure_host.py` records the
one you name. These probes measure an AC-current component; their output is not total GPU
DC power. A different scope also needs its own timing calibration.

The end state has two separate parts:

- **Capture:** SSH, an exclusive Slurm GPU/scope allocation, a cached model,
  raw channel-A samples, and a CUDA profiler trace.
- **Visualization:** a read-only, NumPy-based HTTP server on port 6008 that
  reads completed recordings and opens their matching Perfetto traces. It does
  not acquire data or run GPU work.

## 1. Establish ordinary SSH access

On the workstation, generate a dedicated key if needed. Keep an existing key
instead of overwriting it. Give only the `.pub` file to the provider/operator
for installation in `tenant`'s `authorized_keys`.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/aisb_capture -C aisb-capture-admin
cat ~/.ssh/aisb_capture.pub
```

Join the intended tailnet on the workstation and server if they are not already
connected. On the server, `sudo tailscale up` prints an authentication link when
enrollment is needed; `tailscale ip -4` gives the address to use after a reimage.

```bash
ssh -i ~/.ssh/aisb_capture -o IdentitiesOnly=yes tenant@100.115.194.124
```

In that SSH session:

```bash
hostname
id
sudo -n true
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
lsusb
ls -l /opt/picoscope/lib/libpsospa.so
python3 --version
df -h /home
tailscale ip -4
```

Expect an H200 and a Pico USB device (`0ce9:1020`). Opening the SDK later confirms
the scope's model and serial; the USB product description alone does not establish
whether it has MSO digital ports.

**Fen-managed workspaces:** `SSH destination denied` means the operator must grant
the destination for the current run using the command printed in that error.
Keep the normal SSH client configuration; `-F /dev/null` bypasses configured
routing and is not a test of the managed connection. Once the route works,
`Permission denied (publickey)` is a separate authentication issue: explicitly
select the installed key with `-i` and `IdentitiesOnly=yes`. No WebSocket bridge
is needed for the direct SSH route.

### Optional public SSH through Tailscale Funnel

Participants connect this way, and it also serves an instructor who has not
joined the tailnet. A tailnet administrator first grants the server Funnel
capability: in the [tailnet policy editor](https://login.tailscale.com/admin/acls/file),
merge this object into the `nodeAttrs` array (create the array if it is missing),
keeping its other entries:

```json
{
  "target": ["tag:server"],
  "attr": ["funnel"]
}
```

This grants Funnel to every device tagged `tag:server`. To limit it to this host,
Tailscale also accepts
[IP addresses as node-attribute targets](https://tailscale.com/docs/reference/targets-and-selectors#ip-address).
Then, on the server:

```bash
sudo tailscale funnel --bg --tls-terminated-tcp=443 tcp://127.0.0.1:22
tailscale funnel status
```

If the command prints an enablement URL, complete that administrator step first.
Use `--tls-terminated-tcp`, not raw `--tcp`: the public side must speak TLS, and
the SSH server speaks SSH. Do not enable Proxy Protocol for the unmodified SSH
server. No reboot or SSH daemon change is needed. To remove the mapping, run
`sudo tailscale funnel --tls-terminated-tcp=443 off`; avoid `funnel reset` if other
mappings exist.

On a normal workstation outside the tailnet, wrap SSH in TLS:

```bash
ssh -i ~/.ssh/aisb_capture -o IdentitiesOnly=yes \
  -o 'ProxyCommand=openssl s_client -quiet -connect %h:443 -servername %h -verify_hostname %h -verify_return_error' \
  tenant@amodo-gigabyte-4.pony-regulus.ts.net
```

Verify the SSH host-key fingerprint with the operator on first connection. Funnel
changes the transport, not SSH authentication. HTTP-only outbound proxies may
reject this TLS-wrapped SSH stream; use the authorized direct SSH route in the
managed workspace. Port 6008 remains a private tailnet endpoint in this setup.

Test the public route from a machine **outside** the tailnet. Inside it,
MagicDNS resolves the name to the private address, so the test would not touch
Funnel. Check DNS, the TLS certificate, SSH login, and an HTTP 200 from the
viewer through `ssh -L`. Do not pin Funnel relay IPs in participant
configuration: they can change.

From the US, expect SSH round trips of several hundred milliseconds. To measure
them from the participant venue, run
`power_capture/benchmark_ssh.py --config ~/.ssh/config --output latency.json HOST`
on a workstation. It records connection startup separately from steady-state
echo latency; avoid bulk transfers while it runs.

## 2. Put the capture source on the server

Use a fresh `/home/tenant/aisb` directory. The following workstation commands
export the relevant committed files from the private repository without placing
a GitHub private key on the capture host:

```bash
set -o pipefail
git fetch origin main aisb-instructor
# The exercise and capture code, from main.
git archive --format=tar origin/main -- \
  6.1-side-channel-monitoring 6.2-swarm-analysis aisb_utils build-instructions.sh \
  .gitignore CLAUDE.md AGENTS.md |
  ssh -i ~/.ssh/aisb_capture -o IdentitiesOnly=yes tenant@100.115.194.124 \
    'mkdir -p /home/tenant/aisb && tar -xf - -C /home/tenant/aisb'
# The host setup scripts, from aisb-instructor.
git archive --format=tar origin/aisb-instructor -- instructor_setup/power_capture |
  ssh -i ~/.ssh/aisb_capture -o IdentitiesOnly=yes tenant@100.115.194.124 \
    'tar -xf - -C /home/tenant/aisb && git -C /home/tenant/aisb init'
```

This creates a source snapshot with a local Git directory, which the participant
provisioner uses to enumerate files; it is not a clone with an upstream remote.
The provisioner leaves `instructor_setup/` out of participant copies.
Keep `aisb_utils` and `build-instructions.sh`: the exercise's generated reference
depends on them. For an existing installation, preserve local edits and captured
data before updating its source.

## 3. Install the scheduler and Python environments

On the server:

```bash
sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get update
sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get install -y \
  --no-install-recommends slurm-wlm slurmdbd munge mariadb-server \
  git rsync python3-venv nftables acl

mkdir -p /home/tenant/envs /home/tenant/setup-logs
python3 -m venv /home/tenant/envs/power-inference
source /home/tenant/envs/power-inference/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.55.4 numpy scipy matplotlib termcolor \
  nvidia-ml-py pytest black libcst
python -m pip freeze > /home/tenant/setup-logs/requirements-installed.txt
```

The viewer needs only NumPy. Reuse a provider-created `pico` environment if present:

```bash
if [ ! -x /home/tenant/envs/pico/bin/python ]; then
  python3 -m venv /home/tenant/envs/pico
fi
/home/tenant/envs/pico/bin/python -m pip install numpy
```

Cache the model before requesting a GPU allocation. This download needs no GPU:

```bash
/home/tenant/envs/power-inference/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-0.6B",
    local_dir="/home/tenant/experiments/pico-access/model/Qwen3-0.6B",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
PY
```

The supplied model loader uses this exact path with `local_files_only=True`.
Keep model downloads and package installation outside Slurm allocations.

## 4. Configure Slurm and the probe scale

On a dedicated instrument host with no active jobs:

```bash
cd /home/tenant/aisb
sudo python3 instructor_setup/power_capture/configure_host.py --probe RCP120XS
sinfo -o '%N %P %t %G %l'
cat /etc/aisb/probe.json
ls -l /dev/aisb-scope
```

The script configures Munge, Slurm accounting, and a `capture` partition with
one GPU and one scope. It derives CPU/RAM capacity, creates the scope's udev
alias, and restricts scheduler/database control ports to loopback. The default
job limit is **five minutes**, with a **30-minute maximum**. An unfamiliar
existing Slurm configuration is refused rather than overwritten.

The probe settings must say `RCP120XS`, `50` mV/A, and
`timing_calibration: null`. A timing offset is specific to one scope, so never
copy one measured on another instrument. Re-running host configuration resets
this file, so save any calibration measured later before reconfiguring.

All GPU experiments and scope access belong in exclusive jobs requesting
`--gres=gpu:1,scope:1`. Keep one experiment queued at a time and use five to ten
minutes for normal work. SSH is for editing, submission, and reading results.

## 5. Build and run the acceptance test

First build the reference and check the CPU-only helpers:

```bash
source /home/tenant/envs/power-inference/bin/activate
cd /home/tenant/aisb
./build-instructions.sh --force --reference 6.1-side-channel-monitoring/section1_solution.py
cd 6.1-side-channel-monitoring
python -m pytest -q test_capture_scope.py
cd viewer
/home/tenant/envs/pico/bin/python -m unittest -v test_serve test_import
```

For the first validation, create a fresh output directory name and publish to
the catalog the viewer will read:

```bash
mkdir -p /home/tenant/side-channel-runs /home/tenant/setup-logs
export AISB_RUN_DIR="/home/tenant/side-channel-runs/acceptance-$(date -u +%Y%m%dT%H%M%SZ)"
export AISB_PUBLISH_DIR=/home/tenant/side-channel-data

cat > /home/tenant/setup-logs/acceptance.sbatch <<'SBATCH'
#!/usr/bin/env bash
#SBATCH --partition=capture
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1,scope:1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --job-name=hardware-validation
#SBATCH --output=/home/tenant/side-channel-runs/validation-%j.log
set -euo pipefail
source /home/tenant/envs/power-inference/bin/activate
export HF_HUB_OFFLINE=1
export MPLCONFIGDIR=/home/tenant/.cache/matplotlib
cd /home/tenant/aisb/6.1-side-channel-monitoring
python -u /home/tenant/aisb/instructor_setup/power_capture/validate_hardware.py \
  --output "$AISB_RUN_DIR" --publish "$AISB_PUBLISH_DIR"
SBATCH

AISB_JOB_ID=$(sbatch --parsable /home/tenant/setup-logs/acceptance.sbatch)
echo "$AISB_JOB_ID"
squeue --me
tail -f "/home/tenant/side-channel-runs/validation-${AISB_JOB_ID}.log"
```

`Ctrl-C` stops following the log, not the job. Use `scancel "$AISB_JOB_ID"` if the
job itself must be stopped. Once it finishes:

```bash
sacct -X -j "$AISB_JOB_ID" --format=JobID,State,ExitCode,Elapsed,Timelimit
cat "$AISB_RUN_DIR/validation.json"
squeue --me
```

Require `COMPLETED`, exit `0:0`, and report status `passed`. The test exercises
idle capture, training updates, and one profiled training cycle; it checks
clipping, sample count, probe scale, layer attribution, trailing capture margin,
RMS arithmetic, and a workload-dependent current increase. A successful SDK
call alone does not verify the physical probe signal.

For subsequent runs, use a new `AISB_RUN_DIR` and omit `--publish` from the job
unless preparing a new catalog. The validator deliberately refuses to overwrite
an existing published `reference` recording. Preserve the old capture instead
of deleting it to make a repeated command work.

One 420 ms recording at 0.4 ns contains **1.05 billion int16 samples**, about
2.1 GB. Acceptance creates multiple recordings; allow at least 10 GB free in
the results filesystem in addition to space for the environments and model.

## 6. Run the waveform and Perfetto viewer

After validation, install the supplied persistent service. `AISB_VIEWER_IP`
should be this server's Tailscale IPv4 address:

```bash
cd /home/tenant/aisb/6.1-side-channel-monitoring
AISB_VIEWER_IP=$(tailscale ip -4)
printf 'AISB_VIEWER_HOST=%s\n' "$AISB_VIEWER_IP" |
  sudo tee /etc/aisb/viewer.env >/dev/null
sudo install -m 644 ../instructor_setup/power_capture/aisb-waveform-viewer.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aisb-waveform-viewer
```

The viewer takes a few seconds to prepare its first billion-sample recording.
Check it with:

```bash
systemctl is-active aisb-waveform-viewer
curl --fail --retry 8 --retry-delay 1 --retry-connrefused \
  "http://${AISB_VIEWER_IP}:6008/api/catalog"
```

For machine 4, open
**http://amodo-gigabyte-4.pony-regulus.ts.net:6008/** from a tailnet-connected
browser. Zoom into the waveform to see individual 0.4 ns samples; wider views
use a min/max envelope. The Perfetto button opens the matched CUDA trace with
0.01 and 0.1 ms RMS and the 0.1 ms min/max envelope. Raw samples stay in the
waveform viewer rather than being expanded into billions of Perfetto events.

To support ordinary SSH forwarding to server loopback as well:

```bash
printf 'AISB_VIEWER_UPSTREAM=%s:6008\n' "$AISB_VIEWER_IP" |
  sudo tee /etc/aisb/viewer-forward.env >/dev/null
sudo install -m 644 ../instructor_setup/power_capture/aisb-viewer-forward.socket \
  ../instructor_setup/power_capture/aisb-viewer-forward.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aisb-viewer-forward.socket
curl --fail http://127.0.0.1:6008/api/catalog
```

Then, on a workstation with standard SSH forwarding support:

```bash
ssh -i ~/.ssh/aisb_capture -o IdentitiesOnly=yes \
  -N -L 6008:127.0.0.1:6008 tenant@100.115.194.124
```

Open `http://localhost:6008` while that connection runs. A managed SSH wrapper
may support remote commands without local forwarding; the private
Tailscale viewer URL is independent of that client feature.

Keep visualization data outside the source checkout:

| Path | Purpose |
| --- | --- |
| `/home/tenant/aisb/6.1-side-channel-monitoring` | Capture tools and portable viewer code |
| `/home/tenant/envs/power-inference` | Training and capture environment |
| `/home/tenant/envs/pico` | CPU-only viewer environment |
| `/home/tenant/experiments/pico-access/model/Qwen3-0.6B` | Local model cache |
| `/home/tenant/side-channel-runs` | Full capture outputs, logs, and validation reports |
| `/home/tenant/side-channel-data/recordings/reference` | Viewer raw waveform and summary |
| `/home/tenant/side-channel-data/traces/reference` | Viewer Perfetto trace and summary |

The viewer can be hosted on another CPU machine by copying its code and those
two catalog directories, installing NumPy, and adjusting the service paths.
No GPU, scope SDK, training environment, or administrator credentials are needed
on that visualization host. See the [viewer README](../6.1-side-channel-monitoring/viewer/README.md).

## 7. Provision participant accounts when their key is available

This is separate from verifying the administrator's capture environment. The
accounts accept the `aisb-london-day0` cohort key
(`SHA256:5969CZ5tIOcbBUeX+qRWWz+ppHhcVrmUltiJSCALJqc`), the same key authorized
for `tenant`. The script copies `/home/tenant/aisb` into each new account, so
update that source first (step 2). Accounts
that already exist keep their workspace when the script runs again. With the
intended cohort public key installed at a local path on the server, and no
active capture jobs:

```bash
cd /home/tenant/aisb
sudo python3 instructor_setup/power_capture/provision_participants.py --public-key /path/to/participants.pub
```

The script writes its record to `/var/lib/aisb/participants-20261009.json` and
copies from the template `/opt/aisb/participant-template-20261009`; these file
names are fixed in the script.

The script runs only on `amodo-gigabyte-4`. It creates `participant-1` through
`participant-20`, copies the exercise source without instructor setup files or
credentials, grants access to the shared environment/model, and adds Slurm
associations. It preserves existing participant workspaces and does not grant
sudo. A shared cohort key permits access to all 20 accounts; do not substitute
the administrator's private key.

Before handing out access, log in as two participants through Funnel and submit
the full exercise script from both at the same moment. Slurm should run the jobs
one after the other, each finishing in about 30 seconds, and `squeue --me` should
show each user only its own job. `merge.py` should then give each a trace with
4,802 CUDA kernels and all 28 decoder-layer spans.

Assign one account to each pair. Participants connect through Funnel as
described in the [participant README](../6.1-side-channel-monitoring/README.md#connecting-to-the-gpu-servers).
The shared environment and model stay at their `/home/tenant/...` paths, which
the provisioning ACL makes reachable without listing `/home/tenant`.

**Watch capture disk use.** One 0.42 s capture at 0.4 ns is 2.1 GB, and
nothing deletes old runs. `capture_scope.py` refuses to start a capture once
free space drops below its size plus 1 GiB. Each run goes to `~/side-channel-*`
in the participant's home, on the root disk (about 830 GB free); `/tmp` is a
46 GB tmpfs held in RAM, so keep captures off it. Check with `df -h /`, and when
no job is running remove old runs:

```bash
sudo find /home/participant-* -maxdepth 1 -name 'side-channel-*' -mmin +60 -exec rm -rf {} +
```

**Run 6.2 on the same accounts.** Section 6.2 needs no GPU or Slurm; pairs run it
in their SSH session with the shared environment, and the model calls go to
OpenRouter. Three things make that work:

- **Packages.** The capture environment already has everything in
  `6.2-swarm-analysis/requirements.txt` except `python-dotenv` and `ipykernel`
  (for running cells in VS Code). Install those two as `tenant`; this adds
  packages without upgrading any:

  ```bash
  /home/tenant/envs/power-inference/bin/pip install python-dotenv ipykernel
  ```

- **OpenRouter key.** The 6.2 instructions assume each account already has the
  key in `~/aisb/6.2-swarm-analysis/.env`. The provisioner never copies `.env`
  files, so write it into every account. This reads the key without echoing it
  or putting it on a command line:

  ```bash
  read -rsp "OpenRouter key: " k; echo
  for n in $(seq 1 20); do
    printf 'OPENROUTER_API_KEY=%s\n' "$k" | sudo install -m 600 \
      -o participant-$n -g participant-$n /dev/stdin \
      /home/participant-$n/aisb/6.2-swarm-analysis/.env
  done
  unset k
  ```

  All accounts share the key and its credit limit. One run of each track cost
  about $1 (transcript) and $3 (wiki), before any prompt iteration. Use one key
  per pair with its own limit if one pair must not be able to exhaust it.

- **VS Code interpreter.** VS Code Remote-SSH would otherwise suggest the system
  `python3`, which has none of the packages. Point it at the shared environment
  for every account:

  ```bash
  for n in $(seq 1 20); do
    d=/home/participant-$n/.vscode-server/data/Machine
    sudo -u participant-$n mkdir -p "$d"
    printf '{\n  "python.defaultInterpreterPath": "/home/tenant/envs/power-inference/bin/python"\n}\n' |
      sudo -u participant-$n tee "$d/settings.json" >/dev/null
  done
  ```

  Leave the system `python3` alone: a pair who runs 6.1 with `python3` instead
  of `sbatch` should get an import error, not a capture outside Slurm.

**Refresh workspaces after updating the source.** Provisioning again rebuilds
the template at `/opt/aisb/participant-template-20261009` from
`/home/tenant/aisb` but leaves existing workspaces alone. Copy the template over
them without `--delete`, so pairs keep their own files and the `.env` key:

```bash
for n in $(seq 1 20); do
  sudo rsync -a /opt/aisb/participant-template-20261009/ /home/participant-$n/aisb/
  sudo chown -R participant-$n:participant-$n /home/participant-$n/aisb
done
```

**Remove the participant accounts** after the cohort, or to repeat provisioning
from scratch:

```bash
for n in $(seq 1 20); do
  sudo sacctmgr -i delete user participant-$n
  sudo userdel -r participant-$n
done
sudo setfacl -x g:aisb-participants /home/tenant
sudo groupdel aisb-participants
sudo rm -rf /opt/aisb /var/lib/aisb /etc/tmpfiles.d/aisb-scope-lock.conf
sudo chown tenant:tenant /tmp/pico-workshop-capture.lock
```

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| Fen refuses the SSH destination | Have the operator grant that destination for the current run; retain normal SSH routing. |
| SSH reports `Permission denied (publickey)` | Use the matching private key explicitly and confirm its public half is installed for `tenant`. |
| `psospaSetDigitalPortOff: 0x0000011f` | Update to `main`'s capture helpers. Analog-only 5464E units have no digital ports; only `PICO_NOT_SUPPORTED_BY_THIS_DEVICE` is tolerated. Other errors still fail. |
| No `/dev/aisb-scope` | Check `lsusb`, physical USB connection, native SDK installation, and the udev configuration before submitting another job. |
| No clear current response during GPU work | Check probe/integrator power, channel A, coil placement, and scale. Use the [four-channel diagnostic](#investigate-a-missing-signal) inside Slurm. |
| NVIDIA driver/library mismatch | Compare the loaded driver and NVML library; preserve the working vendor stack. A reboot is not the default repair. |
| Viewer unavailable | Check `systemctl status aisb-waveform-viewer`, `journalctl -u aisb-waveform-viewer -n 50`, Tailscale connectivity, and the catalog paths. |
| Waveform and CUDA boundaries differ slightly | Timing is uncalibrated on this scope. Measure alignment for this instrument; do not copy another serial's offset or shift the trace simply to hide disagreement. |

A passing acceptance run takes about 40 seconds of its five-minute allocation.
It captures 1.05 billion unclipped samples at 0.4 ns, 4,802 CUDA kernels, and
all 28 decoder-layer spans. Median idle/active 0.1 ms current RMS is about
0.38/8.9 A (over 20×), and NVIDIA readings range from about 70 to 210 W. The
requested 20 ms polling interval does not establish the driver's sensor update
rate. The saved graph shows forward, backward, and optimizer activity.

Before the rental ends or the provider reimages the host, export completed
recordings and reports. Transfer the small trace and summary first on a slow
connection, then the raw `.npy` files for full resolution.

### Investigate a missing signal

Run these from `/home/tenant/aisb/6.1-side-channel-monitoring`, each in an
exclusive job with `--gres=gpu:1,scope:1` like the acceptance test.

`../instructor_setup/power_capture/diagnose_channels.py --output NEW-DIRECTORY`
records all four channels during four short GPU load pulses. It writes the raw
ADC array, a plot in millivolts, and NVIDIA driver readings; using volts avoids
assuming which channel has the probe. If no channel responds, check
probe/integrator power, the scope cable, and which conductor the coil surrounds
before repeating the acceptance test.

To plot an already captured acceptance run without another GPU job, pass
`--existing-run ORIGINAL-RUN --output NEW-ANALYSIS` to `validate_hardware.py`.
`--publish` still works on a weak-signal recording: the viewer title says
**probe check required**, the report says `failed`, and the command exits with
status 1. Publication does not mean the hardware passed.

For a suspected multi-second synchronization error, run
`../instructor_setup/power_capture/long_sweep.py --output NEW-DIRECTORY`. It
captures all four channels for 60 seconds at about 5 µs intervals: 10 seconds
idle, unequal 2/4/6-second GPU bursts with 5-second gaps, and 28 seconds of
trailing idle. It records both NVIDIA power APIs, utilization, host clock
boundaries, and when the scope reports completion. Inspect `rms.png`,
`envelope.png`, and `lag-search.png` with `report.json`: look for all three
bursts at one consistent lag, since the largest correlation in noise alone is
not an offset. At this sample rate the 30 MHz probe signal can alias, so the
10 ms RMS and min/max bins describe the retained samples, not all
high-frequency energy.
