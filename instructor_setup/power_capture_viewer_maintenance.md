# Viewer setup and maintenance

The viewer code is in `6.1-side-channel-monitoring/viewer/` on `main`; run the
commands below from there. The exercise's source of truth remains
`6.1-side-channel-monitoring/section1_solution.py`. Do not change the exercise
when updating the viewer.

## Start locally

Use Python 3.10 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python serve.py
```

Open **http://127.0.0.1:6008/**. The six archived Perfetto recordings work
immediately. Raw waveform controls become available for each recording that has
both `recordings/<id>/channel-a-adc.npy` and `recordings/<id>/summary.json`.
A downloaded 30–175 ms crop uses ID `reference`. Complete raw bundles and the
**Import recording** control are documented in the
[viewer README](../6.1-side-channel-monitoring/viewer/README.md#import-a-raw-recording).
Imports preserve all samples and persist under `recordings/imports/`. They are
enabled only for loopback listeners; shared listeners remain read-only.

Use `--recordings /absolute/path/to/recordings` to keep ADC data on another disk.
The server builds min/max and RMS reductions once at startup, memory-maps the
raw arrays, and serves only the selected display interval. Allow time for that
initial reduction before opening the page. The reference crop uses about 725 MB
of disk; raw data and Python environments are ignored by Git.

## Host on Tailscale

The public archive is now hosted at **https://waveforms.aisb.dev/** using
[Cloudflare Pages and US R2](power_capture_viewer_hosting.md). It retains the original six captures
and six [attention/MLP comparison captures](https://waveforms.aisb.dev/attention-comparison.html),
raw-sample zoom, original RMS arrays, calibration metadata, and Perfetto traces.
The following Tailscale setup remains useful for local capture servers.

On the machine that has the files, bind to its Tailscale address:

```bash
.venv/bin/python serve.py --host "$(tailscale ip -4)" --port 6008
```

Keep the process in a persistent terminal such as tmux, or your existing service
manager. The URL is `http://<machine-name>.<tailnet>.ts.net:6008/`. If port 6008
already has a server, test the copy on `--port 6010` before replacing that service.
There is no need to reboot the acquisition machine or open the oscilloscope.

The Perfetto button opens `https://ui.perfetto.dev`, downloads the selected gzip
trace, and hands it to the new tab with a source/origin-checked `postMessage`
handshake. Allow the popup and accept Perfetto's open-trace prompt if shown.
Internet access is needed to load Perfetto. Plotly 3.1.1 loads from its CDN,
falling back to the vendored file if the CDN is unavailable.
If the popup is blocked, use the trace download link and open the file manually.

## Files and conventions

- `serve.py`: portable backend for the archived frontend's HTTP API. The
  original remote backend was not available during export; do not describe this
  file as its original source.
- `static/`: cleaned frontend and vendored Plotly, with its license. Do not
  reformat the minified Plotly distribution.
- `traces/<id>/`: original `trace.json.gz` and full-capture `summary.json`.
- `traces/manifest.json`: source URLs, compressed sizes, and download hashes.
  The `rms-001-20261010` revision adds 0.01 ms RMS to all six local archives;
  original source hashes are retained alongside the revised hashes.
- `recordings/<id>/`: local raw ADC data and its matching metadata; never stage
  this directory. Cropped data must use cropped metadata, not the full-capture
  summary from `traces/`.
- `recording_bundle.py`: size-bounded bundle validation and extraction with
  fixed filenames, SHA-256 checks, and no archive-controlled destination paths.
- `static/import.js`: uploads a browser File without copying it into a huge
  JavaScript ArrayBuffer, then selects the newly imported capture.

The server accepts only catalogued capture IDs and explicit static/data paths.
It supports HEAD and single byte-range downloads, including for large ADC files.
Acquisition scripts, model weights, SSH keys, and machine configuration do not
belong in this folder.

When cropping another recording, keep all samples in the requested interval,
update sample count and duration, clip/rebase phase intervals, and advance both
the acquisition origin and `perfetto.capture_zero_trace_ms` by the crop offset.
Preserve the original metadata and calibration uncertainty. Never shift the
waveform to make its peaks match execution labels.

The attention comparison additionally offers user-controlled display alignment
with spring sliders and optional FFT-peak/correlation matching. This transforms
waveform, phase shading, FFT frequency, and audio on a common display timeline,
labels the display as aligned, and preserves the recorded times
in hover and the duration table. It must never change raw data, exported
timestamps, or the stated clock-calibration uncertainty. See the fine RMS and
alignment details in the [hosting guide](power_capture_viewer_hosting.md).

## Verify a change

```bash
.venv/bin/python -m unittest discover -p 'test_*.py' -v
```

Then open the viewer, inspect the full envelope, zoom until individual raw
samples appear, choose an RMS window, and open the matching Perfetto trace.
Switch to a recording without installed raw samples and check that its Perfetto
button still works. Keep gzip traces compressed: their on-disk Git blob size is
what matters for GitHub's file limit.
