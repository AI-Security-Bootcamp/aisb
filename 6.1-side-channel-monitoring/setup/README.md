# Instrument-host setup and validation

This operator setup supports the section's observable engineering outcomes:
submit an exclusive GPU/scope job, obtain unclipped ADC samples, retain the actual
probe scale, and associate activity with CUDA execution. It is provided
infrastructure, not an additional participant coding exercise.

The capture host is `amodo-gigabyte-4` (machine 4): an H200 NVL, an analog-only
PicoScope 5464E, and an RCP120XS current probe at 50 mV/A on channel A.

The host runs a single-node Slurm cluster with partition `capture`, one `gpu`
resource, one `scope` resource, five-minute default jobs, and a 30-minute maximum.
Scope ownership is serialized by scheduling plus the SDK adapter's cooperative
lock. Munge authenticates scheduler traffic; local MariaDB/slurmdbd provide
`sacct`. The setup blocks scheduler/database control ports on non-loopback
interfaces.

## Provision a prepared H200/Pico host

The vendor-provided NVIDIA driver, Pico `libpsospa.so`, and Python 3.14 are already
installed. Preserve the driver and kernel. Do not reboot the host as part of
provisioning: these rented hosts have had SSD enumeration problems that needed a
provider-assisted power cycle.

Install `slurm-wlm slurmdbd munge mariadb-server git rsync python3-venv nftables`.
Clone this repo into `/home/tenant/aisb`. Create
`/home/tenant/envs/power-inference`, using CUDA Torch 2.9.1+cu128,
Transformers 4.55.4, NumPy, SciPy, Matplotlib, termcolor, `nvidia-ml-py`, pytest,
black, and libcst. Cache `Qwen/Qwen3-0.6B` at
`/home/tenant/experiments/pico-access/model/Qwen3-0.6B` before class. Model loading
inside the exercise is local-only.

Configure Slurm and the probe scale:

```bash
sudo python3 setup/configure_host.py --probe RCP120XS
```

The script derives CPU/memory topology from `slurmd -C`, declares a stable scope
device alias through udev, and creates `/etc/aisb/probe.json`. It refuses to replace
an existing Slurm configuration not marked as managed by this setup. Database
credentials remain in a mode-0600 `slurmdbd.conf`; SSH keys and credentials are not
part of the repo or viewer distribution.

`tenant` is the existing administrator account. Participants use the accounts
described below, without administrative sudo access.

## Participant accounts

The host has `participant-1` through `participant-20`, with UIDs 2101–2120.
Each has a mode-0700 home, a writable source copy at `~/aisb`, and a Slurm
association with default account `workshop`. The copies contain the exercise
files, without the administrator's credentials or Git metadata. Existing
participant workspaces are preserved when provisioning runs again.

To provision a prepared host, supply the workshop **public** key:

```bash
sudo python3 setup/provision_participants.py --public-key /path/to/participants.pub
```

The script creates group `aisb-participants` and grants it traversal of
`/home/tenant`, allowing access to the existing read-only environment and model
cache. It does not grant home-directory listing or access to `tenant/.ssh`.
The shared scope lock is root-owned `root:users`, mode 0660; a tmpfiles rule
preserves it across boots and excludes it from age-based cleanup. Keep that
single lock path across all copies of the capture helper.

Participants activate the shared environment with:

```bash
cd ~/aisb/6.1-side-channel-monitoring
source /home/tenant/envs/power-inference/bin/activate
```

The accounts accept the `aisb-london-day0` cohort key, fingerprint
`SHA256:5969CZ5tIOcbBUeX+qRWWz+ppHhcVrmUltiJSCALJqc`. Anyone holding its private
key can select any participant account; use separate keys if identities must be
restricted to their assigned users. No participant has sudo access.

The script writes its record to `/var/lib/aisb/participants-20261009.json` and
copies from the template `/opt/aisb/participant-template-20261009`. See the
[participant SSH instructions](../README.md#connecting-to-the-gpu-servers)
for the Funnel connection example.

Before handing out access, check a participant SSH login and a short exclusive
GPU/scope job. Two participants submitting at the same moment should run one
after the other, and each should see only its own job in `squeue --me`.

## Acceptance test

From the repo root, use the prepared environment to build the reference:

```bash
source /home/tenant/envs/power-inference/bin/activate
./build-instructions.sh --force --reference 6.1-side-channel-monitoring/section1_solution.py
cd 6.1-side-channel-monitoring/viewer
python -m unittest -v test_serve.py
cd ..
sbatch --partition=capture --nodes=1 --ntasks=1 --gres=gpu:1,scope:1 \
  --exclusive --time=00:05:00 --job-name=hardware-validation \
  --output=/home/tenant/side-channel-runs/validation-%j.log \
  --wrap='python -u setup/validate_hardware.py --output /home/tenant/side-channel-runs/NEW-RUN'
```

Create the log parent directory first and choose a fresh output path each time.
The test runs the actual generated reference: idle acquisition, two unit tests,
model warm-up, continuous training capture, and profiled training capture. It then
merges the trace and checks clipping, sample count, probe scaling, CUDA layer
attribution, trailing margin, direct RMS arithmetic, and an active/idle RMS ratio
above three. NVIDIA power/utilization is logged independently at a requested
20 ms polling interval; this does not imply a 20 ms sensor update rate.

The output includes raw scope recordings, CUDA/Perfetto traces, `validation.json`,
`analysis.npz`, `nvidia-driver.csv`, and `validation.png`. A successful script plus
Slurm `COMPLETED` / `0:0` is the acceptance criterion. A weak or absent current
response is a failure even if CUDA itself runs. A passing run takes under a minute
and records about 1.05 billion unclipped samples at 0.4 ns, with 28 decoder-layer
spans in the trace.

`--publish /home/tenant/side-channel-data` additionally creates a separate, fresh
viewer catalog from the profiled recording. It contains only raw samples, a
summary, and the merged trace. Run the viewer with:

```bash
python viewer/serve.py --host HOST_TAILSCALE_IP --port 6008 \
  --recordings /home/tenant/side-channel-data/recordings \
  --traces /home/tenant/side-channel-data/traces
```

For a persistent service, create a small NumPy environment at
`/home/tenant/envs/pico` and install the supplied service, bound to the host's
Tailscale address:

```bash
printf 'AISB_VIEWER_HOST=%s\n' "$(tailscale ip -4)" | sudo tee /etc/aisb/viewer.env
sudo install -m 644 setup/aisb-waveform-viewer.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aisb-waveform-viewer
```

The service only reads the prepared catalog. After publishing a new catalog,
restart it to load the catalog.

The probe measures nominal AC current, not total DC GPU power. Exact conductor
coverage is unconfirmed. The scope has no verified timing calibration, so the
merger marks it uncalibrated and the viewer says so. Do not copy another
instrument's timing offset.

### Investigate a missing signal

`setup/diagnose_channels.py --output NEW-DIRECTORY`, submitted with the same
exclusive Slurm resource request, records all four channels during four short GPU
load pulses. It writes the raw ADC array, a plot in millivolts, and NVIDIA driver
readings. Using volts for this check avoids assuming which channel has a probe.
If no channel responds, check probe/integrator power, the scope cable, and which
conductor the coil surrounds before repeating the acceptance test.

To obtain diagnostic plots from an already captured acceptance run, without
running another GPU job, use `--existing-run ORIGINAL-RUN --output NEW-ANALYSIS`.
The optional `--publish` still works on a weak-signal recording: the viewer title
explicitly says **probe check required**, the report says `failed`, and the
command exits with status 1. Publication does not mean the hardware passed.

For a possible multi-second synchronization error, submit
`setup/long_sweep.py --output NEW-DIRECTORY` with the same Slurm request. It captures
all four channels continuously for 60 seconds at the nearest native interval to
5 microseconds, with 10 seconds of idle baseline, unequal 2/4/6-second GPU bursts,
5-second gaps, and 28 seconds of trailing idle time. It records both NVIDIA power
APIs (including `NVML_FI_DEV_POWER_INSTANT`), utilization, host clock boundaries,
and when the scope first reports completion. The returned interval and sample
count are checked against the SDK timebase and requested duration.

Inspect `rms.png`, `envelope.png`, and `lag-search.png` alongside `report.json`.
The script searches lags of ±20 seconds; the largest noise correlation alone is
not evidence of an offset. Look for all three unequal bursts at a consistent lag.
Readiness timing bounds gross acquisition delay but does not calibrate sample zero.
At this lower sample rate, the 30 MHz probe signal can alias: the 10 ms RMS and
min/max bins describe the retained native samples, not all high-frequency energy
or extrema. Raw ADC samples are retained for further inspection.

## Participant access

[Tailscale Funnel](https://tailscale.com/docs/features/tailscale-funnel) provides
public SSH access without a participant VPN client. It forwards TLS port 443 to
the host's local SSH port and needs an OpenSSL TLS wrapper in SSH's ProxyCommand;
SSH port forwarding then works normally. See
[Funnel setup and connection commands](FUNNEL.md).

The host is in the UK, so expect SSH round trips of several hundred milliseconds
from the US. Use `benchmark_ssh.py --config PATH --output results.json HOST [HOST ...]`
to measure small-message latency from the participant venue. SSH host aliases and
identities belong in the supplied config file. The script records
connection/process startup separately from steady-state echo RTT.

The viewer can also be reached through ordinary SSH forwarding to server loopback:
forward `127.0.0.1:6008` with `ssh -L` (the `aisb-viewer-forward` socket provides
that endpoint). Keep Slurm and database ports private.

To cut repeated transatlantic round trips, host the CPU-only viewer and completed
data near participants, with HTTPS and authentication. Copy each completed
recording once: the small Perfetto archive first, then the 2.1 GB raw waveform in
the background. The viewer supports trace-only catalog entries while the raw
samples are unavailable.
