# Re-run the attention-ablation captures

The scripts and the results are in
[`6.1-side-channel-monitoring/experiments/attention_ablation/`](../6.1-side-channel-monitoring/experiments/attention_ablation/README.md)
on `main`. They produced the six captures behind the hosted
[attention comparison](https://waveforms.aisb.dev/attention-comparison.html).

These scripts adapt the existing instrument-host runner; they do not require
participants to replace their exercise or training loop. Review the paths in
the Slurm scripts before reuse. Capture directories are intentionally not
overwritten.

The Slurm scripts expect an experiment root such as
`/home/tenant/experiments/attention-ablation-<id>/`; adjust their paths first.

1. Copy the scripts from `6.1-side-channel-monitoring/experiments/attention_ablation/` into `src/`, create `logs/`, and use the
   existing `power-inference` environment and local Qwen3-0.6B checkpoint.
2. Copy `workshop/capture/capture.py` and its `probe.json` into `src/`. For this
   host's existing managed lock file, change its lock open mode from `a` to
   `r+` in that isolated copy. The lock must already exist with the configured
   shared ownership/permissions. Keep the original helper directory on
   `PYTHONPATH`, as shown in `capture.sbatch`.
3. The Slurm scripts put `nvml-compat/` first on `LD_LIBRARY_PATH`. Use it only
   if the system NVML library is newer than the loaded NVIDIA driver: then place
   the `libnvidia-ml.so.1` matching the loaded driver there. Otherwise remove
   that override.
4. Run `preflight.py` for every variant inside a GPU Slurm allocation, and run
   `test_workload.py` in the same Python environment. `AISB_ATTENTION_VARIANT`
   selects the condition. A fresh output directory is required per run.
5. Submit `capture.sbatch`. Its six-element array runs serially (`%1`), requesting
   GPU and scope exclusively, with a five-minute limit per job. Each job takes
   about 15 seconds. Do not acquire from the login shell.
6. Once all capture jobs finish, run `export_results.py <experiment-root>` with
   the existing `pico` environment. This CPU-only step produces viewer bundles,
   validated Perfetto traces, and `comparison.json`. Exporting after acquisition
   keeps these CPU reductions out of the measurement window.

`preflight.sbatch` runs the five non-baseline preflights; check the efficient
baseline separately. `capture.sbatch` includes all six.
The raw files are each 2.10 GB and stay outside Git. The Cloudflare
[preparation/deployment instructions](power_capture_viewer_hosting.md) describe
publishing bundles with a fresh capture ID and R2 prefix. The public comparison
page's data is in `6.1-side-channel-monitoring/viewer/static/attention-comparison.json`.
