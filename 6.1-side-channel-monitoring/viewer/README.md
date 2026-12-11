# Waveform viewer

The viewer shows a captured current waveform next to its CPU/CUDA execution
trace. It needs no GPU, oscilloscope, PyTorch, or PicoSDK.

## Hosted viewer

The [hosted viewer at waveforms.aisb.dev](https://waveforms.aisb.dev/) has the
pre-captured recordings, including the
[Baseline](https://waveforms.aisb.dev/?capture=reference) and
[Granite MoE](https://waveforms.aisb.dev/?capture=granite-moe) training cycles,
and needs no connection to the GPU server.

The [attention comparison](https://waveforms.aisb.dev/attention-comparison.html)
shows six training cycles of the same model with different attention
implementations, or with its attention or MLP branches bypassed:

- Choose **0.001 ms (1 µs)** or **0.0001 ms (100 ns)** RMS. Zooming fetches
  finer detail; the wide view preserves RMS extrema instead of dropping peaks.
- Use the two spring sliders to the right of each graph to shift and stretch it.
  Hold left/right to adjust; release to recenter the knob and retain the change.
  **Auto-align FFT peaks** estimates stretch from spectral peaks and shift from
  waveform correlation, leaving weak matches unchanged. **Match forward bounds**
  matches profiler boundaries. **Overlay traces** compares signals on one plot.
  Recorded timings stay intact.
- **Align by peaks** lets you choose a fixed source and a target to move. Click
  two source peaks (S1, S2), then the corresponding target peaks (T1, T2).
  Each click snaps to the highest original RMS sample within ±10 horizontal
  pixels. The fourth pick shifts and stretches the target to match both pairs.
  **Undo point** corrects a pick; Escape cancels. Zoom first to distinguish nearby
  peaks. It also works in overlay mode and with previously adjusted traces.
- Name a preset and **Save scalings** / **Load scalings**. Presets include the
  viewport, RMS window, and reference. **Export JSON** / **Import JSON** move
  them between browsers.
- **FFT in place** replaces the displayed traces with their spectra, preserving
  the time selection. Frequencies follow each trace's time stretch. Clear
  **Log FFT amplitude (dB)** for a linear amplitude axis in amperes.
- **Play shown signals** mixes the aligned traces on their shared timeline;
  each graph also has a **Listen** button for that trace alone. Playback includes
  silence introduced by shifts and is slowed to 0.1× by default. The optional
  spectrogram follows the same displayed time/frequency coordinates. Analysis
  uses uniform samples before display reduction and reports any bandwidth limit.

These are single captures: use them to interpret waveform structure, not to
estimate timing distributions. The probe measures the AC component of current,
so its RMS is neither total GPU current nor DC power.

Every hosted Perfetto trace includes 0.01 and 0.1 ms RMS tracks. **Open in
Perfetto** pins both. The shorter RMS window changes smoothing, not the
instrument's timing uncertainty.

## Import a raw recording

Download a complete raw bundle:

| Recording | Raw bundle | Raw samples after extraction |
| --- | --- | --- |
| Baseline training cycle | [reference-raw.aisb.zip, 1.26 GB](https://traces.aisb.dev/side-channels/2026-10-09/reference/reference-raw.aisb.zip) | 1,050,000,000 int16 samples; 2.10 GB |
| Granite MoE training cycle | [granite-moe-raw.aisb.zip, 1.27 GB](https://traces.aisb.dev/side-channels/2026-10-09/granite-moe/granite-moe-raw.aisb.zip) | 1,050,000,000 int16 samples; 2.10 GB |

Both retain the entire 420 ms recording at 0.4 ns, with no cropping or
downsampling. Each ZIP contains `channel-a-adc.npy`, matching `summary.json`,
`trace.json.gz`, and a `bundle.json` inventory with hashes. See the
[raw manifest](https://traces.aisb.dev/side-channels/2026-10-09/raw-downloads.json)
and [archive checksums](https://traces.aisb.dev/side-channels/2026-10-09/RAW-SHA256SUMS).
The trace inside a bundle lacks the 0.01 ms RMS track; download the trace
separately (below) to get both RMS windows.

From this directory, start the viewer on your own machine (Python 3.10 or newer):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python serve.py
```

Open **http://127.0.0.1:6008/**, choose the downloaded file under **Import
recording**, and click **Load bundle**. Leave it compressed. Upload progress is
followed by checksum validation and waveform preparation; the recording opens
when ready. Allow approximately 5 GB of free disk per import. Preparation scans
every sample once, then zooming uses the prepared reductions and memory mapping.

Imported files persist under `recordings/imports/<unique-id>/` and return after
a server restart. Repeated imports receive separate IDs and do not replace
existing recordings. `--imports /path/to/directory` selects another storage disk.
Import is available only when the server listens on `127.0.0.1` or `localhost`.

The overview shows exact min/max envelopes; close zoom reveals each raw sample.
RMS windows include 0.01, 0.1, 0.5, and 2 ms. **Open in Perfetto** uses the
included execution trace and its original timing metadata.

## Recordings

Choose a recording and click **Open in Perfetto**, or download a trace below and
open it directly at [ui.perfetto.dev](https://ui.perfetto.dev/). Every trace contains
CPU/CUDA execution and **AC current RMS 0.01 ms (A)** and
**AC current RMS 0.1 ms (A)** counters. Where present, layer annotations and
NVIDIA driver readings are included.

| Recording | Workload | Compressed size | Trace |
| --- | --- | ---: | --- |
| Original recording | One training cycle | 12.17 MB | [reference](traces/reference/trace.json.gz) |
| Workshop practice | One training cycle, with layer annotations | 12.19 MB | [pilot-layer-labels](traces/pilot-layer-labels/trace.json.gz) |
| Challenge A | One training cycle | 11.68 MB | [challenge-a](traces/challenge-a/trace.json.gz) |
| Granite MoE | One training cycle | 14.03 MB | [granite-moe](traces/granite-moe/trace.json.gz) |
| Qwen3-30B-A3B | One inference pass | 51.92 MB | [qwen3-30b-a3b-inference](traces/qwen3-30b-a3b-inference/trace.json.gz) |
| Qwen3-32B | One inference pass | 11.70 MB | [qwen3-32b-inference](traces/qwen3-32b-inference/trace.json.gz) |

The Baseline and Granite MoE traces can also be downloaded from
[traces.aisb.dev](https://traces.aisb.dev/waveform-viewer/2026-10-10-rms-001/reference/trace.json.gz)
([Granite MoE](https://traces.aisb.dev/waveform-viewer/2026-10-10-rms-001/granite-moe/trace.json.gz)).
Download URLs, exact sizes, and SHA-256 hashes are in
[traces/manifest.json](traces/manifest.json). Capture settings and clock alignment
are in each recording's `summary.json`.

Only the imported recordings have raw waveforms. To view the raw waveform of
another recording, put its `channel-a-adc.npy` and `summary.json` under
`recordings/<recording-id>/`. `--recordings` and `--traces` select other
directories for raw recordings and traces.

Plotly loads from its CDN, with a bundled copy as an offline fallback under its
[MIT license](static/plotly-LICENSE.txt).
