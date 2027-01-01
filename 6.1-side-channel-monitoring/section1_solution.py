# %%
"""
# Day 6 — Section 1: Power Side Channels

GPUs are the backbone of the computation for DNNs, and modern models can draw hundreds of watts when
in use. In this exercise, we'll take a look at what information we can get from looking
at a GPU's power usage, and if we can get any interesting information out of this side channel.

We will capture forward, backward, and optimizer activity
and compare the electrical signal with CUDA execution traces.

<!-- toc -->

## Content & Learning Objectives

### Hardware and recording

Understand how a GPU is connected to power, and how we can capture power data.

> **Learning Objectives**
> - Trace power from the mains to GPU circuits, and explain why it matters where the probe sits.
> - Explain the probe/scope and plot a recording.

### A training workload

Prepare a training loop with forward pass, backward pass, and optimizer.

> **Learning Objectives**
> - Write a small, repeatable training step whose phases can be measured separately.

### Capture the workloads

Capture the current drawn during one training step.

> **Learning Objectives**
> - Record and understand one continuous waveform containing a complete training step.

### Attribute CUDA execution

Use `torch.profiler` to peek at GPU activity.

> **Learning Objectives**
> - Add phase and layer annotations and distinguish CPU launch time from GPU execution.

### Combine the measurements

Put both recordings on one timeline and look at correlations.

> **Learning Objectives**
> - Inspect current RMS and min/max alongside CUDA layers.
> - Estimate layer count from repeated waveform structure, then check it against execution.

### Change the workload

Test which waveform features distinguish different inputs to the same model.

> **Learning Objectives**
> - (Optional) Measure batch-size effects on step time and throughput.

## Setup

Everything in this section runs on the shared GPU server, not on your RunPod
pod. Connect with `ssh aisb-gpu` as described in the
[README](README.md#connecting-to-the-gpu-servers). Your workspace on the server
is `~/aisb/6.1-side-channel-monitoring`.

You write a single Python file, `~/aisb/6.1-side-channel-monitoring/section1_execute.py`,
and add to it as you go. For every exercise, copy its code blocks to
the **end** of this file and fill in the missing functions.

You never run this file directly: not with `python3` in a terminal, and not
from VS Code (the Run button or the debugger), which is only for editing it.
The system `python3` lacks the packages, and the GPU and scope may only be
used inside a Slurm job: a run outside one can overlap another pair's
recording and spoil it. Instead, you submit the whole file as a job each time,
as described in
[Submit a Slurm job](#submit-a-slurm-job) below.

Each job starts a fresh Python process, so the file must include its imports,
helper functions, and any model setup it needs; it cannot rely on variables
from an earlier run.

<details><summary>Primer: what is Slurm?</summary>

[Slurm](https://slurm.schedmd.com/quickstart.html) is a job scheduler for
shared compute machines. Instead of running a program directly, you submit it
as a **job** that says which resources it needs, here a GPU and the
oscilloscope, and for how long. Slurm queues the job until those resources are
free, runs it, and saves its output to a log file.

All pairs share one GPU and one oscilloscope. Slurm runs one job at a time on
them, so no other pair's work runs during your recording and adds to its
current. You will use four commands:

| Command | What it does |
| --- | --- |
| `sbatch` | Submit a job; prints its job ID |
| `squeue` | List queued and running jobs |
| `scancel` | Cancel a job |
| `sacct` | Show a finished job's state and exit code |

</details>

The exercises record three things in turn: the GPU at rest (an **idle
recording**, which shows the background signal), one training step, and the
same step with a CUDA profiler running. Each exercise ends with a block that
runs its capture and saves plots. When you reach the next one, replace the
previous capture/plotting block with the new one, keeping the helper functions
and model setup it uses. This keeps each short job focused on one experiment.

The `sbatch` command below runs your script with the prepared Python
environment in `/home/tenant/envs/power-inference`, and the model is already on
the server, so there is nothing to install or download. Each run creates a fresh output directory in your
home directory, such as `~/side-channel-abc123`, and prints its path to the job
log. A 0.42 s recording takes 2.1 GB of disk, and the server's disk is shared by
all pairs, so delete runs you no longer need with `rm -rf ~/side-channel-abc123`.

**Start by pasting the code below into `section1_execute.py`.** It has no
exercise yet, so you don't need to run it.
"""

import sys
from pathlib import Path

# Make the workspace root importable (so `from aisb_utils import report` works),
# regardless of how deeply the file is nested.
_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report

import functools
import json
import tempfile
import time

import matplotlib
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from capture_scope import Scope

# Slurm jobs save plots to files without opening a graphical window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Keep each run's recordings together without overwriting earlier captures.
# Use the home directory: /tmp on the server is small and held in memory.
OUTPUT = Path(tempfile.mkdtemp(prefix="side-channel-", dir=Path.home()))
print("Output directory:", OUTPUT)

# %%
r"""
### Submit a Slurm job

Slurm queues your script until the requested hardware is available. The examples
use an instructor-configured `capture` partition with resources `gpu:1` and
`scope:1`; use the names provided by your instructor if they differ. Request
both resources and an exclusive node so other scheduled work cannot overlap
your measurement.

After completing an experiment's code, run these commands **in your SSH
terminal on the server**:

```bash
cd ~/aisb/6.1-side-channel-monitoring
sbatch --partition=capture --nodes=1 --ntasks=1 \
    --gres=gpu:1,scope:1 --exclusive --time=00:01:00 \
    --job-name=side-channel --output=slurm-%j.out \
    --wrap='/home/tenant/envs/power-inference/bin/python -u section1_execute.py'
```

The one-minute limit includes Python startup, model loading, warmup, and scope
download. Time waiting in the queue does not count. Keep one submission pending
at a time, and wait for it to finish before editing the script for the next run:
`sbatch` saves the wrapper command, not a copy of your Python file.

`sbatch` prints a job ID, such as `Submitted batch job 12345`. Replace `12345`
below with your ID. Use `squeue --me` to see whether your job is pending or
running; a finished job disappears from `squeue`, and short jobs can finish
within seconds. Once the job starts, its output and errors appear in
`slurm-12345.out` in the same directory:

```bash
squeue --me
tail -f slurm-12345.out
```

Press Ctrl-C to stop following the log; the job continues. To cancel the job
itself, use `scancel 12345`. After it finishes, check its status:

```bash
sacct -j 12345 --format=JobID,State,Elapsed,ExitCode
```

Look for `COMPLETED` and exit code `0:0`. The log prints the run's output
directory, such as `/home/participant-1/side-channel-abc123`. To view a saved
plot or trace, copy it to your laptop with `scp`, as each exercise shows. For `FAILED`, read the traceback. For `TIMEOUT`,
check that you are running only the intended experiment; arrange a longer limit
with the instructor if that experiment cannot finish in a minute. An interrupted
capture is not a complete waveform. See the [Slurm submission reference](https://slurm.schedmd.com/sbatch.html)
for the options used here.

## Hardware and an Idle Recording

### Where to measure

A GPU receives electricity through several stages of power conversion.
In the diagram below, the **power distribution unit (PDU)** distributes
mains AC to the servers. Inside each server, a **power supply unit (PSU)**
converts it to 12 V DC. **Voltage regulators** near the chips reduce that to
the voltages their circuits need, shown here as below 1 V. “PoL” means point
of load: the regulator sits close to the circuit it supplies.

The second diagram moves the AC-to-DC conversion to shared power shelves in
the rack. These supply a 50 V bus, which each tray converts again before the
final regulators. Both arrangements bring power from the mains to the chips
through several converters. See [here](https://www.ti.com/lit/ta/ssztdb4/ssztdb4.pdf)
for more details on the trends in datacentre power distribution.

![diagram 1](resources/ti-traditional-server-power.png)

![diagram 2](resources/ti-ai-server-power.png)

Why does the measurement position matter? Several components can share
the same power source - many server racks can share the same AC busway,
the trays of a rack can share the same busbar, many components on the motherboard
can share the same PSU, and so on. So, the closer you are to the component
you want to measure, the more accurate your readings will look. However, you
can still get some amount of signal from more aggregate sources - for example,
you can distinguish a rack with an idle GPU from a rack that is
using GPUs most of the time from just looking at the AC supply to the system. 

Computation changes the current demand as transistors switch and charge or
discharge small capacitances. Nearby **capacitors** can supply a short burst
of current before the upstream supply responds. In
[this decoupling diagram, page 2](https://www.ti.com/content/dam/videos/external-videos/en-us/9/3816841626001/6313253251112.mp4/subassets/notes-decoupling_capacitors.pdf#page=2),
follow the high-frequency current loop between the capacitor and load.
The source replenishes that charge over time. A sharp pulse at the chip can
therefore appear smoother further upstream; wiring resistance, inductance,
and regulator response also shape what reaches the probe.

### From current to voltage

The server uses an **RCP120XS Rogowski probe**: a flexible coil closed around
a conductor.
Changing current creates a changing magnetic field, inducing a voltage in the
coil. This initially measures *how quickly* the current changes. An electronic
**integrator** converts the coil signal into an output proportional to current
within the probe's frequency range. See [this explainer](https://www.pemuk.com/support/the-rogowski-coil)
for an overview of how the probe works.

A steady current produces no changing field. The probe therefore measures
the **AC component** — variations or ripple — even when attached to a DC
supply cable. A nearly flat, zero reading can coexist with a GPU drawing
substantial power. The other important bit to remember is that the loop
measures the net enclosed current: putting
both a supply wire and its return inside it makes their contributions cancel.
We haven't confirmed which wires our coil encloses. In
[a study](https://arxiv.org/abs/2609.00309) with the same kind of probe on an
H200, it enclosed all positive wires of the GPU's power cable.

### From voltage to a waveform

A digital oscilloscope displays voltage against time. In the example below,
the horizontal axis is time and the vertical axis is voltage: flat sections
show a constant voltage, and the edges show transitions between levels.
The Z-axis label refers to display brightness; our saved waveform will contain
voltage samples and their timing.

![Oscilloscope waveform](resources/tek-waveform-axes.png)

The next diagram shows how the scope acquires those samples. Follow the signal
from the input amplifier (**Amp**), which scales the voltage, through the
**analog-to-digital converter (A/D or ADC)**, which turns it into integer counts.
The sampling clock sets when these conversions happen. Acquisition memory
holds the samples so they can be processed and displayed after the event.

![Digital storage oscilloscope pipeline](resources/tek-dso-acquisition.png)

If you are interested in exploring further, you can read Tektronix's
[Oscilloscope Basics](https://www.tek.com/en/documents/primer/oscilloscope-basics)
and [Oscilloscope Types](https://www.tek.com/en/documents/primer/oscilloscope-types)
primers.

Our PicoScope records a finite block into its own memory, then downloads it
[over USB](https://www.picotech.com/helpfiles/psospa-api/blockmodeoverview.html).
We have supplied `capture_scope.py` to interface with the scope, so that you have
a clean API to be able to access the readings. The outputs will be in `scope.npy` and
`scope.json`.

Once we have the ADC counts (which correspond to the voltage at the oscilloscope’s input),
we can convert them back to volts using the saved voltage range and ADC scale.
Dividing by the installed probe’s sensitivity gives the AC component of the current, in amperes.
To plot current, we reverse two conversions: ADC counts to probe voltage,
then probe voltage to current. The RCP120XS sensitivity is **50 mV/A = 0.05 V/A**.
Other probes differ (the RCP60XS uses 100 mV/A), so the capture helper reads
`/etc/aisb/probe.json` and saves the actual host's gain in each recording.
A 0.25 V output represents 5 A for the RCP120XS, within the probe's usable
frequency range:

```text
probe_voltage_V = counts × range_v / adc_max
current_A       = probe_voltage_V / (sensitivity_mV_per_A / 1000)
time_s         = sample_index × interval_s
```

For example, at ±10 V with `adc_max = 32767`, about 819 counts means 0.25 V,
then about 5 A. Your conversion uses the saved settings so it works when either
the range or the probe changes.

Several settings determine what detail survives this measurement:

| Setting or limit | Our setup | Effect on the recording |
| --- | --- | --- |
| Voltage range and resolution | ±10 V; 16-bit ADC | Outside the range, peaks clip. A wider range spreads the same ADC levels over more volts. Bit count alone does not specify noise or accuracy. |
| Sample interval | 0.4 ns, or 2.5 billion samples/s | More frequent digitization does not undo filtering before the ADC. |
| Analog bandwidth | RCP120XS: 34 Hz–30 MHz | The sensor attenuates sufficiently slow and fast variations; bandwidth is different from sample rate. Check the installed model/revision in the [Micsig specifications](https://www.micsig.com/RCPxilie/25.html). |
| Input impedance and coupling | 1 MΩ; DC coupling | The 1 MΩ input loads the **probe output**, not the GPU feed. DC coupling preserves the incoming voltage's DC component; it cannot recover what the probe rejected. |
| Record length | Duration / sample interval | A 2 ms recording contains 5 million samples (10 MB as int16); 420 ms uses 2.1 GB. |

<details><summary>Is there a shunt resistor in this measurement?</summary>

A shunt measures current using the voltage drop across a resistor inserted
in the power path: `V = I R`. Our Rogowski probe uses magnetic induction;
50 mV/A describes its conversion gain. It does not imply a physical 50 mΩ
resistor in the GPU feed. Similarly, the scope's 1 MΩ input loads the probe's
output, not the GPU supply.

</details>

### Exercise 6.1.1: Capture and Explain the Signal

> **Difficulty**: 2/5
> **Importance**: 5/5

Implement `current_amps` using the acquisition metadata, then record and plot
the first 10 µs of an idle recording in amperes.

Keep working in the same `section1_execute.py`, adding each block below to the
end of the file, after the setup code you pasted earlier:

1. Paste the next block, which holds `current_amps`, its test and
   `read_capture`, and fill in `current_amps`.
2. Paste the idle-recording block that follows it.
3. From the `6.1-side-channel-monitoring` directory, submit the file with the
   `sbatch` command from [Submit a Slurm job](#submit-a-slurm-job). Don't run
   it with `python3` or from VS Code: the job is what gives you the GPU and the
   scope.
4. When `sacct` shows `COMPLETED`, read `slurm-<jobid>.out`. It should report
   that the test passed and print the path of `idle.png`. If the test fails,
   the job stops before recording and the log shows the failure.
"""


def current_amps(counts, meta):
    """Convert signed ADC counts using the acquisition's voltage range and probe gain."""
    if "SOLUTION":
        volts = np.asarray(counts, dtype=np.float64) * meta["range_v"] / meta["adc_max"]
        return volts / (meta["sensitivity_mV_per_A"] / 1000)
    else:
        # TODO: Cast counts to float64 array and convert it to volts, then volts to amperes using meta.
        # Hint: look at meta["range_v"] and meta["adc_max"]
        return np.zeros_like(counts, dtype=float)


@report
def test_current_amps(solution):
    meta = {"range_v": 2, "adc_max": 32000, "sensitivity_mV_per_A": 50}
    result = solution(np.array([-4000, 0, 4000], dtype=np.int16), meta)
    assert np.allclose(result, [-5, 0, 5]), f"Expected [-5, 0, 5] A, got {result}"
    meta["range_v"] = 1
    result = solution(np.array([4000], dtype=np.int16), meta)
    assert np.allclose(result, [2.5]), f"Use the saved voltage range; got {result}"
    assert solution(np.array([], dtype=np.int16), meta).size == 0
    meta.update(range_v=2, sensitivity_mV_per_A=100)
    result = solution(np.array([-4000, 0, 4000], dtype=np.int16), meta)
    assert np.allclose(result, [-2.5, 0, 2.5]), f"Use the probe gain from metadata (100 mV/A here), not a hard-coded 50 mV/A; got {result}"
    # At the lab's ±10 V range, 4000 counts × 10 no longer fits into int16.
    meta.update(range_v=10, sensitivity_mV_per_A=50)
    result = solution(np.array([-4000, 4000], dtype=np.int16), meta)
    assert np.allclose(result, [-25, 25]), f"Expected [-25, 25] A at a 10 V range, got {result}; did the int16 counts overflow?"
    print("  Signed values, scaling, and empty input passed.")


test_current_amps(current_amps)


def read_capture(run):
    """Open the raw array without loading a multi-GB capture into RAM."""
    meta = json.loads((run / "scope.json").read_text())
    assert meta["status"] == "completed", "Capture did not complete"
    assert meta["overflow_mask"] == 0, "Clipped input: do not interpret this capture"
    raw = np.load(run / meta["raw_file"], mmap_mode="r")
    assert len(raw) == meta["samples"], "Missing samples"
    return raw, meta


"""
Here's how you can use the Scope. Entering `with scope:` starts a fixed-duration
recording; leaving it waits for completion and downloads the samples. Here the
body does no work, so you will see the machine's background activity during
the requested 2 ms. Add this block to the end of `section1_execute.py` and
submit the file as described above.
"""

idle = OUTPUT / "idle-01"
scope = Scope(idle, duration_s=0.002, interval_ns=0.4)
with scope:
    # You can do some GPU operations here
    pass
raw, meta = read_capture(idle)
n = min(len(raw), round(10e-6 / meta["interval_s"]))
plt.plot(np.arange(n) * meta["interval_s"] * 1e6, current_amps(raw[:n], meta))
plt.xlabel("Time (µs)")
plt.ylabel("AC current (A)")
plt.tight_layout()
plt.savefig(idle / "idle.png")
plt.close()
print("Idle plot:", idle / "idle.png")

# %%
"""
After the job completes, copy the plot to your laptop and open it, using the
output directory from your job log:

```bash
# Run this on your laptop, not on the server.
scp aisb-gpu:side-channel-abc123/idle-01/idle.png .
```

As an extension, see what creating a tensor on the GPU, multiplying matrices or
adding them looks like. This needs four changes to the block above:

- Run the operation once before the recording: the first GPU call takes hundreds of ms.
- Record for 20 ms (`duration_s=0.02`).
- End the `with` block with `torch.cuda.synchronize()`, which waits for the GPU.
- Plot every 100th sample of the whole recording instead of its first 10 µs.

<details><summary>Summary</summary>

Supply and return currents approximately cancel inside a single probe loop.
The ADC converts the probe's voltage to counts; your code reverses that scale
and divides by sensitivity. Steady current is absent from this AC measurement,
so near-zero output does not imply an unpowered GPU. Faster sampling cannot
reconstruct an event lost earlier in the measurement path. Negative values can
represent ripple below the local mean, not negative total power. Moving nearer
the load can expose faster events; moving upstream can mix more loads and more
filtering.

</details>

## Measuring Training

We now have a way to measure current. To learn what the changes mean, we need
a workload whose operations we can identify. A training step gives us several:
the forward pass evaluates the model, the backward pass computes gradients,
and the optimizer updates parameters. We will later look for their boundaries
in the recording.

The supplied loader prepares a small Qwen model and an optimizer. We'll use
random input ids as their meaning does not matter for this experiment; 
their shape determines how much work the model does. Use PyTorch's
[train_loop example](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html#optimization-loop)
if you need the training pattern.

<details><summary>Interface reference: tokens and causal-language-model loss</summary>

`tokens` is a `torch.long` tensor of shape `[batch_size, sequence_length]` on the
same device as the model. The supplied model accepts
`model(input_ids=tokens, labels=tokens, use_cache=False)` and returns `.loss`.
It shifts the prediction targets internally. Calling `backward()` accumulates
parameter gradients; the optimizer changes parameters. BF16 model parameters
and integer token IDs serve different purposes. No tokenizer is needed for
random token IDs. For more details, see the [Qwen3 forward interface](https://huggingface.co/docs/transformers/model_doc/qwen3#transformers.Qwen3ForCausalLM.forward).

</details>

### Exercise 6.1.2: One Training Step

> **Difficulty**: 2/5
> **Importance**: 4/5

Implement `train_step`:
It should perform one parameter update and return the detached scalar loss.
The test runs two successive updates so it can catch gradients left over from
the previous call. Once it passes, use the loop below to run three steps on the GPU.

Add both blocks below to the end of `section1_execute.py`. Delete the
idle-recording block from Exercise 6.1.1 (the block that starts with
`idle = OUTPUT / "idle-01"`), but keep `current_amps` and
`read_capture`: later exercises use them. Then submit the file with the same
`sbatch` command and check `slurm-<jobid>.out` for the test result and three
loss values.
"""


def load_model():
    """Supplied host-specific loader; use a cached model and a fixed attention backend."""
    from transformers import AutoModelForCausalLM

    torch.manual_seed(4158)
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(
        "/home/tenant/experiments/pico-access/model/Qwen3-0.6B",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    return model, optimizer


def train_step(model, optimizer, tokens):
    """Update model parameters once, without accumulating an earlier step's gradients."""
    if "SOLUTION":
        optimizer.zero_grad(set_to_none=True)
        output = model(input_ids=tokens, labels=tokens, use_cache=False)
        output.loss.backward()
        optimizer.step()
        return output.loss.detach()
    else:
        # TODO: zero the gradients, compute loss, backpropagate, and update parameters.
        pass


@report
def test_train_step(solution):
    # A tiny CPU model checks actual parameter updates without a GPU or download.
    from types import SimpleNamespace

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, input_ids, labels, use_cache=None):
            assert use_cache is False, "Training should disable the inference KV cache, pass use_cache=False to the model call"
            assert torch.equal(input_ids, labels), "Use tokens as the causal-LM labels"
            return SimpleNamespace(loss=((self.weight * input_ids.float() - 1) ** 2).mean())

    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tokens = torch.tensor([[1, 2]])
    # Two steps distinguish correct updates from accidental gradient accumulation.
    for expected_weight, expected_loss in [(0.55, 0.125), (0.575, 0.10625)]:
        loss = solution(model, optimizer, tokens)
        assert isinstance(loss, torch.Tensor) and loss.ndim == 0, "Return a scalar tensor"
        assert not loss.requires_grad, "Return the loss detached from its autograd graph"
        assert torch.isclose(loss, torch.tensor(expected_loss)), f"Unexpected loss: {loss}"
        assert torch.isclose(
            model.weight, torch.tensor(expected_weight)
        ), f"Expected parameter {expected_weight}, got {model.weight.item()}; check gradient clearing/update"
    print("  Two training updates and detached losses passed.")


test_train_step(train_step)

"""
Use a batch of eight sequences, each containing 512 token IDs:
"""

model, optimizer = load_model()
for _ in range(3):
    tokens = torch.randint(model.config.vocab_size, (8, 512), device="cuda")
    loss = train_step(model, optimizer, tokens)
    print(loss.item())
torch.cuda.synchronize()

# %%
"""
These iterations warm up CUDA and allocate optimizer state. We will record
the next step, after those one-time costs. Each iteration draws fresh random
tokens, so the loss does not need to decrease for the step to be working.

`torch.cuda.synchronize()` makes our script wait for all computations on the GPU to complete. 

## Capture the Workload

The idle capture showed background activity. Now we want one continuous
recording that includes idle time, a training step, and a return to idle.
This lets us compare activity within one waveform without having to align
separate captures.

There is a timing detail to handle first: PyTorch normally queues CUDA work
and returns control to Python before the GPU has finished. Reaching the end
of `train_step` therefore does not establish that it is idle.
[`torch.cuda.synchronize()`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html)
waits for queued work to finish. Synchronizing before acquisition clears earlier
work from the baseline; synchronizing after the step keeps its completion
inside the scope context.

### Exercise 6.1.3: One Continuous Training Waveform

> **Difficulty**: 3/5
> **Importance**: 5/5

Implement `capture_step` using `with scope:`. Include a 20 ms idle lead-in,
CPU batch preparation, transfer to the GPU, and one complete training step.
Use `Scope(run, duration_s=0.42, interval_ns=0.4)` and place synchronization
where the capture needs it.

The job below also saves an overview plot. Plotting needs neither the GPU nor
the scope, so analysis code that makes no new recording can run in your SSH
session without a job, with `/home/tenant/envs/power-inference/bin/python
your_script.py`. Keep anything that creates a `Scope` in the Slurm job.

Add the blocks below to the end of `section1_execute.py`, keeping the model
loading and warm-up loop from Exercise 6.1.2, and submit the file again.
After you have the graphs, see what information on the training process you
can get from just looking at the power draw of the device.
"""


def capture_step(run, model, optimizer, batch_size=8, sequence_length=512):
    """Record a complete warmed-up step and its CPU batch preparation in one block."""
    if "SOLUTION":
        torch.cuda.synchronize()
        scope = Scope(run, duration_s=0.42, interval_ns=0.4)
        with scope:
            time.sleep(0.02)
            tokens = torch.randint(
                model.config.vocab_size, (batch_size, sequence_length)
            ).pin_memory()
            tokens = tokens.to("cuda", non_blocking=True)
            loss = train_step(model, optimizer, tokens)
            torch.cuda.synchronize()
        return loss
    else:
        # TODO: Put acquisition boundaries around batch preparation and completed GPU work.
        return torch.tensor(0.0)


"""
### Seeing the whole step

At 0.4 ns per sample, this recording contains just over a billion samples.
Plotting all of them across a screen would obscure the structure we want to
inspect. The helper below summarizes local signal amplitude using
**root mean square (RMS)**: `sqrt(mean(current**2))` over a short window.

For example, readings of +4 A and −4 A have a signed mean of zero but an RMS
of 4 A. Squaring before averaging keeps alternating ripple from cancelling.
Here we use a 0.1 ms window, evaluated every 1 µs. All raw samples contribute,
and the original file remains available for a closer look. RMS describes the
amplitude of this probe's AC signal; it does not give total DC current or watts.
"""


def plot_overview(run):
    """Supplied bounded-memory reduction: every sample contributes to the RMS curve."""
    from merge import centered_rms, reduce_samples

    raw, meta = read_capture(run)
    stride = round(1e-6 / meta["interval_s"])
    gain = float(current_amps(np.array([1]), meta)[0])
    energy, _, _ = reduce_samples(raw, stride, gain)
    rms = centered_rms(energy)  # 100 x 1 µs energy bins: a 0.1 ms RMS window.
    fig, ax = plt.subplots(figsize=(14, 4), dpi=200)  # large enough to zoom in
    ax.plot(np.arange(len(rms)) / 1000, rms, linewidth=0.5)
    ax.set(xlabel="Time since sample zero (ms)", ylabel="AC current RMS, 0.1 ms (A)")
    fig.tight_layout()
    fig.savefig(run / "overview.png")
    return fig, ax


run = OUTPUT / "training-01"
loss = capture_step(run, model, optimizer)
print("Loss:", loss.item())
fig, ax = plot_overview(run)
plt.close(fig)
print("Training plot:", run / "overview.png")

# %%
"""
Copy `overview.png` from the completed job's `training-01` directory to your
laptop with `scp`, as before, and open it. Look for the transition from the
idle lead-in to sustained activity. Then zoom in: can you
see repeated groups within it? Do those groups have distinct boundaries, or
could several different divisions explain the same waveform? Save your
annotated plot before using execution labels to resolve the ambiguity.

The [web viewer](https://waveforms.aisb.dev/) is a
useful comparison with prepared recordings. Use Matplotlib for your new raw
files; that viewer expects a separate prepared bundle, not a `scope.npy` upload.

## Correlating CUDA Execution

We have candidate regions in the waveform, but their shape alone does not
tell us which operation produced them. PyTorch's profiler records the
operations launched by the CPU and the kernels executed on the GPU. We can also
add our own labels to forward, backward, and optimizer work.

[record_function](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.profiler.record_function.html)
annotates a region of **CPU code**. As we saw when placing
the capture boundaries, that region can end before its CUDA work does.
The profiler also records CPU-to-GPU correlations, which let us follow an
operation to its kernels. The supplied `annotate_layers` wrapper adds a name
around each decoder layer's forward method; we will use those
correlations in the next section to construct the corresponding GPU spans.

For this diagnostic recording, we will also synchronize at the end of each
major GPU phase. That makes the phases easier to separate, but adds waiting
that can change the execution timing. Experiment with what the traces look like
with and without the synchronization points.

### Exercise 6.1.4: Explain the Waveform with a Profiler

> **Difficulty**: 3/5
> **Importance**: 5/5

Implement `profile_step` by adapting your capture function. Use the
[profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
to record CPU and CUDA activities and input shapes. Finally, export the trace to
`str(run / "torch.json")`, where the next steps look for it.

Expand `train_step` into named regions using `record_function`. The next section
expects these names:

`Step data_loading`, `Step host_to_device`, `Step zero_grad`, `Step forward`,
`Step backward`, `Step optimizer`.

Place a synchronization at the end of transfer, forward, backward, and optimizer,
inside their respective annotations. Add the supplied layer wrapper once to
your model before making the capture.

In `section1_execute.py`, delete the Exercise 6.1.3 run block (the block that
starts with `run = OUTPUT / "training-01"`). Keep everything else: the imports,
function definitions, and model setup/warm-up, because each job runs the file
from a fresh process. Add the blocks below to the end of the file and submit it
with the same `sbatch` command.
"""


def annotate_layers(model):
    """Supplied Qwen decoder annotations; call once per freshly loaded model."""

    def wrap(forward, index):
        @functools.wraps(forward)
        def annotated(*args, **kwargs):
            with record_function(f"Layer {index:02d} forward"):
                return forward(*args, **kwargs)

        return annotated

    for index, layer in enumerate(model.model.layers):
        layer.forward = wrap(layer.forward, index)


def profile_step(run, model, optimizer, batch_size=8, sequence_length=512):
    """Save synchronized phase annotations and raw current for the same training step."""
    if "SOLUTION":
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
        ) as prof:
            torch.cuda.synchronize()
            scope = Scope(run, duration_s=0.42, interval_ns=0.4)
            with scope:
                time.sleep(0.02)
                with record_function("Step data_loading"):
                    tokens = torch.randint(
                        model.config.vocab_size, (batch_size, sequence_length)
                    ).pin_memory()
                with record_function("Step host_to_device"):
                    tokens = tokens.to("cuda", non_blocking=True)
                    torch.cuda.synchronize()
                with record_function("Step zero_grad"):
                    optimizer.zero_grad(set_to_none=True)
                with record_function("Step forward"):
                    output = model(input_ids=tokens, labels=tokens, use_cache=False)
                    torch.cuda.synchronize()
                with record_function("Step backward"):
                    output.loss.backward()
                    torch.cuda.synchronize()
                with record_function("Step optimizer"):
                    optimizer.step()
                    torch.cuda.synchronize()
        prof.export_chrome_trace(str(run / "torch.json"))
        return output.loss.detach()
    else:
        # TODO: Capture and profile one complete training step using the sequence below.
        # The model and optimizer are already loaded and warmed up by the calling code.
        # Copy the training phases out here instead of calling train_step, so that
        # each phase can have its own record_function annotation. This is a fairly API-heavy
        # function, so feel free to peek at the solution if you've spent over 5 minutes on this.
        #
        # 1. Initialize the scope for this run.
        # 2. Start the PyTorch profiler.
        # 3. Start the waveform recording inside the profiler context.
        # 4. Prepare a batch and put its token IDs on the GPU.
        # 5. Clear gradients from the previous training step.
        # 6. Run the forward pass and compute the loss.
        # 7. Run the backward pass.
        # 8. Update the model parameters.
        # 9. Finish both recordings and export the execution trace to str(run / "torch.json").
        # 10. Return output.loss.detach() as a scalar tensor.
        return torch.tensor(0.0)


annotate_layers(model)  # do this just once in your script
run = OUTPUT / "profiled-01"
loss = profile_step(run, model, optimizer)
print("Loss:", loss.item(), "Trace:", run / "torch.json")

# %%
"""
Copy the json from the SSH host to your laptop, using the output directory
from your job log:

```bash
# Run this on your laptop, not on the server.
scp aisb-gpu:side-channel-abc123/profiled-01/torch.json .
```

Open it with “Open trace
file” at [ui.perfetto.dev](https://ui.perfetto.dev). This shows an execution
timeline showing you when operations ran.
Find a forward-layer annotation and follow it to the GPU kernels it launched.
Type `Layer 05 forward` into the search box and press Enter to step through its
two hits: the launch on the CPU thread, and the execution on the GPU's `stream 7`.
The F key zooms to the selected hit; W and S zoom in and out. To get from a launch to
its kernel, click a `cudaLaunchKernel` slice below the CPU hit, then the link under
"Following Flows". Without the server, do this in the instructors'
[recording with layer labels](viewer/traces/pilot-layer-labels/trace.json.gz).

Then locate backward and optimizer work. Record their durations and explain
one visible gap using the CPU and GPU tracks.

## Combine the Measurements

Use `merge.py` to combine the scope recording and profiler trace in Perfetto.

For comparison, the instructors' [pre-captured traces](README.md#pre-captured-data)
include RMS current. For their raw samples and min/max envelopes, [import a raw recording](viewer/README.md#import-a-raw-recording).

RMS smooths brief peaks. The **min/max envelope** preserves the lowest and
highest current in each interval.

| View | What each point means |
| --- | --- |
| RMS | Centered 0.01 and 0.1 ms RMS windows, each emitted every 1 µs. |
| Minimum/maximum envelope | Smallest/largest raw sample in each nonoverlapping 0.1 ms bin, timestamped at its center. |
| Raw `scope.npy` | Every ADC sample at 0.4 ns. Inspect a short slice in Matplotlib. This track is too big for Perfetto to render. |

### Exercise 6.1.5: Count Layers from Current Activity

> **Difficulty**: 3/5
> **Importance**: 5/5

`merge.py` is in the same directory as your script. It only reads files, so
you run it in your SSH session rather than as a Slurm job:

1. Open `merge.py` in your editor and set the two settings near the top. `RUN`
   is the `profiled-01` directory inside the output directory from your 6.1.4
   job log:

   ```python
   RUN = Path("/home/participant-1/side-channel-abc123/profiled-01")
   INCLUDE_ENVELOPE = True
   ```

2. Run it on the server:

   ```bash
   cd ~/aisb/6.1-side-channel-monitoring
   /home/tenant/envs/power-inference/bin/python merge.py
   ```

3. Copy the result to your laptop and open it with “Open trace file” at
   [ui.perfetto.dev](https://ui.perfetto.dev):

   ```bash
   # Run this on your laptop, not on the server.
   scp aisb-gpu:side-channel-abc123/profiled-01/perfetto.json.gz .
   ```

The merger checks for clipping, incompatible acquisition settings, and
CUDA work outside the capture; investigate any failed check before continuing.

In Perfetto, open the groups at the top and zoom into the forward pass of the track
`AC current RMS 0.1 ms (A)`. Count the repeats, then check your number against
`GPU decoder layers`. Without the server, use the recording with layer labels from 6.1.4.

The scope and the profiler have separate clocks. `uncalibrated timing` in the name of the
current's group means that nobody has measured the offset between them on this server; on an
earlier one it was about 0.1 ms. So you can match a peak to a layer (about 1 ms long), but not
to a single kernel (most take less than 0.1 ms).

<details><summary>How many layers in your model?</summary>

Qwen3-0.6B has 28 decoder layers. These pictures show the instructors' baseline,
first its current in the [web viewer](https://waveforms.aisb.dev/?capture=reference):
![trace](resources/captured_trace.png)

and then its forward pass in Perfetto:
![perfetto](resources/perfetto.png)

Here, the forward pass shows 28 similar peaks about 1.1 ms apart, one at the start of each
layer. The three taller peaks after them aren't decoder layers: they come from the output
layer and the loss.

Your merged file should show the same kind of pattern, but its groups have other names:
`AC current (...)`, `Workload phases` and `GPU decoder layers`. It has no NVIDIA power
track.

</details>

## Change the Workload

The model's layers stay the same when we change batch size, but the work
inside each layer changes. A larger batch might take longer per step while
processing more tokens per second. We can measure both effects and see
whether the waveform makes the batch size distinguishable.

### Optional Exercise 6.1.6: Various Variations

> **Difficulty**: 4/5
> **Importance**: 1/5

Here are variations you can test to try to extract even more data from the side channel:
- varying `batch_size` and `sequence_length` in `profile_step`, for example 8 × 512, 16 × 512
  and 16 × 256 (the step has to fit into the 0.42 s recording; 8 × 512 took us about 0.12 s).
  In Perfetto, compute tokens per second from the durations of the `Step ...` phases, and look up
  the `Input Dims` of `aten::scaled_dot_product_attention`. Which of the two tells 8 × 512 from 16 × 256?
- varying the input data (all 0s vs all 1s, etc)
- varying the attention implementation: on the server, the model call uses PyTorch's memory-efficient
  attention, `attention_mask={"full_attention": None}` in the call gives FlashAttention (a faster kernel
  for the same computation), and `attn_implementation="eager"` in `load_model` gives separate matrix
  products ([our recordings of all three](https://waveforms.aisb.dev/attention-comparison))

## Summary

- The measurement location and power-delivery circuit determine which activity
  reaches the probe.
- Power usage waveform structure can reveal workload information. You can infer the number of
  layers. A step takes longer the more tokens it processes, but its length alone doesn't give
  away the batch size.

Further reading:
- [Workload Identification with Physical Side Channels for AI Governance](https://arxiv.org/pdf/2609.00309) (Gargiulo and Kulp, 2026): tells training from inference by the power draw of one H200, measured with a Rogowski probe as in this section
- [A High-Speed, Long-Distance and Wall-Penetrating Covert Channel Based on EM Emanations from DRAM Clock](https://zihaozhan.github.io/files/2022highspeed.pdf) (Zhan et al., 2022)
- [When LoRa Meets EMR: Electromagnetic Covert Channels Can Be Super Resilient](https://www.cs.cityu.edu.hk/~jhuan9/papers/emlora21sp.pdf) (Shen et al., 2021)
- [Graphics Peeping Unit: Exploiting EM Side-Channel Information of GPUs to Eavesdrop on Your Neighbors](https://par.nsf.gov/servlets/purl/10357428) (Zhan et al., 2022)
- [Leveraging EM Side-Channel Information to Detect Rowhammer Attacks](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9152769) (Zhang et al., 2020)
- [A New Side-Channel Vulnerability on Modern Computers by Exploiting Electromagnetic Emanations from the Power Management Unit](https://www.cse.wustl.edu/~roger/566S.s21/09065580.pdf) (Sehatbakhsh et al., 2020)
"""
