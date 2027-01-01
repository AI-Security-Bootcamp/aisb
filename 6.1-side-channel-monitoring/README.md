# 6.1 — Power side channels

**Suggested time:** 2 hours, working in pairs. The first 15 minutes cover the
measurement hardware and an idle capture.

**Exercises:** [Participant instructions](section1_instructions.md).

| Area | Prerequisites coming in | Learning outcomes |
| --- | --- | --- |
| Engineering | Create a PyTorch tensor with a specified shape and device; write a forward/loss/backward/optimizer step | Submit a standalone script to Slurm and inspect its logs/results; place acquisition boundaries around completed CUDA work; export a CPU/CUDA timeline; retain the metadata needed to combine independent recordings |
| ML | Explain what a batch, forward pass, backward pass, and parameter update represent | Identify these phases in a trace; optionally (6.1.6), distinguish batch-size and sequence-length effects on throughput and kernel shapes |
| Security | - | Test whether an observer of supply-current variation can infer model depth or workload shape; separate evidence from alternative explanations |
| Theory | - | Convert ADC counts to nominal current; explain bandwidth, sampling, RMS, and timing uncertainty; explain why a current probe cannot reveal total DC power in this setup |

## Background

- Texas Instruments, [Data centers evolve to meet AI's massive power needs](https://www.ti.com/lit/ta/ssztdb4/ssztdb4.pdf)
- Tektronix, [Oscilloscope Basics](https://www.tek.com/en/documents/primer/oscilloscope-basics)
- [slurm basics - `sbatch`](https://slurm.schedmd.com/sbatch.html)
- PyTorch [Optimization Loop](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html#optimization-loop)

## Connecting to the GPU servers

This section does not use your RunPod pod. Instead, you connect to a dedicated
GPU server with an oscilloscope attached, which all participants share:

- **Tailscale tunnel:** you reach the server over SSH through a Tailscale
  Funnel tunnel. The instructions below set up that connection.
- **Slurm:** each pair submits its GPU and oscilloscope work as a Slurm job.
  Slurm runs one job at a time, so pairs cannot interfere with each other's
  measurements.

Run these commands on your own laptop or workstation. Tailscale Funnel requires
OpenSSH and OpenSSL; you do not need to install Tailscale or join the tailnet.

### SSH Configuration

Add this to `~/.ssh/config`. **Replace `participant-1` with the account your
instructor assigns to your pair**; each pair has its own account and workspace.

```sshconfig
Host aisb-gpu
    HostName amodo-gigabyte-4.pony-regulus.ts.net
    User participant-1
    IdentityFile ~/.ssh/YOUR_PRIVATE_KEY
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ForwardAgent no
    ProxyCommand openssl s_client -quiet -connect %h:443 -servername %h -verify_hostname %h -verify_return_error
```

<details>
<summary>On macOS</summary>

The `openssl` that ships with macOS may not accept the options above. If the
connection fails, use these lines under `Host aisb-gpu` instead, after
`HostName`, `User` and `IdentityFile`:

```sshconfig
    IdentitiesOnly yes
    StrictHostKeyChecking ask
    ForwardAgent no
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ProxyCommand openssl s_client -quiet -connect %h:443 -servername %h -verify_return_error
```

With macOS's `openssl`, these lines don't check the server's certificate. So ask
your instructor for the fingerprint of the server's SSH host key, and compare it
with the one that `ssh` shows at the first connection.

</details>

<details>
<summary>On Windows</summary>

Windows has no `openssl`. Install [Git for Windows](https://gitforwindows.org/)
and use its copy: replace the last line of the configuration with

```sshconfig
    ProxyCommand "C:\Program Files\Git\usr\bin\openssl.exe" s_client -quiet -connect %h:443 -servername %h -verify_hostname %h -verify_return_error
```

Keep the full path for Git Bash too: `openssl` alone is a native Windows build
there, and with those the connection stalls or hangs. If this line fails as
well, connect from WSL, where the configuration above works unchanged.

</details>

### Connect through Tailscale Funnel

With that configuration saved, connect to the server:

```bash
ssh aisb-gpu
```

<details>
<summary>Direct SSH connection command</summary>

```bash
ssh -i ~/.ssh/YOUR_PRIVATE_KEY \
    -o 'ProxyCommand=openssl s_client -quiet -connect %h:443 -servername %h -verify_hostname %h -verify_return_error' \
    participant-1@amodo-gigabyte-4.pony-regulus.ts.net
```

</details>

## Pre-captured data

You can also access pre-captured data here
[https://waveforms.aisb.dev](https://waveforms.aisb.dev).

If you cannot connect to the machines, or are self-studying this module, you can use these links to download the
capture data.

Download a Perfetto archive(trace.json.gz) and select **Open trace file** at
[ui.perfetto.dev](https://ui.perfetto.dev/)

| Recording | Perfetto download | Acquisition metadata |
| --- | --- | --- |
| Baseline training cycle | [trace.json.gz, 12.17 MB](https://traces.aisb.dev/waveform-viewer/2026-10-10-rms-001/reference/trace.json.gz) | [summary.json](https://waveforms.aisb.dev/api/summary?capture=reference&v=rms-001-20261010) |
| Small MoE: Granite-3.1-1B-A400M | [trace.json.gz, 14.03 MB](https://traces.aisb.dev/waveform-viewer/2026-10-10-rms-001/granite-moe/trace.json.gz) | [summary.json](https://waveforms.aisb.dev/api/summary?capture=granite-moe&v=rms-001-20261010) |

For the full raw waveform, download the entire capture file:

- [Baseline raw bundle, 1.26 GB](https://traces.aisb.dev/side-channels/2026-10-09/reference/reference-raw.aisb.zip)
- [Granite MoE raw bundle, 1.27 GB](https://traces.aisb.dev/side-channels/2026-10-09/granite-moe/granite-moe-raw.aisb.zip)

These contain the 1.05 billion samples at 0.4 ns across the original 420 ms,
matching calibration metadata, and the Perfetto trace. To view, start the
[local viewer](viewer/README.md#import-a-raw-recording), choose **Import recording**,
select the `.aisb.zip`, and click **Load bundle**. The waveform view can then
show min/max envelopes, RMS, or individual samples. Allow approximately 5 GB
of free disk space per import. The shared public viewer already has these
recordings; local import keeps your downloaded data on your own machine.

To use a bundle in the exercises without the server, unpack it and save this as `scope.json`
next to `channel-a-adc.npy` (it fits both bundles):

```json
{"status": "completed", "overflow_mask": 0, "raw_file": "channel-a-adc.npy",
 "samples": 1050000000, "interval_s": 4e-10,
 "range_v": 10, "adc_max": 32767, "sensitivity_mV_per_A": 50}
```

`read_capture` and `plot_overview` then work on that folder. Like the tests of 6.1.1 and 6.1.2,
they need Linux or macOS and the [main requirements](../requirements.txt), but no GPU.

6.1.2 and 6.1.4 also run without the server, on Linux with an NVIDIA GPU with 10 GB: load
`"Qwen/Qwen3-0.6B"` without `local_files_only=True`, and use a batch of 2 instead of 8. In 6.1.4,
create the folder with `run.mkdir(parents=True)` and put `contextlib.nullcontext()` in place of
`Scope(...)`. For 6.1.5, skip `merge.py` and use the recording with layer labels that 6.1.4 links.
