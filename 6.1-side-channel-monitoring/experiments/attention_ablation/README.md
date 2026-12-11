# Attention implementations and residual-branch ablations

[Open the six-condition comparison](https://waveforms.aisb.dev/attention-comparison.html).
Each row links to the full waveform viewer and **Open in Perfetto**. The
comparison uses 0.1 ms RMS curves with common time/current axes. Perfetto includes
CUDA execution, decoder-layer spans, separate attention/MLP forward spans,
0.01 and 0.1 ms RMS, and the exact minimum/maximum in each 0.1 ms interval. Individual
viewers retain every original 0.4 ns sample.

## Conditions and observations

Captured with an H200 NVL, a PicoScope 5464E, and an RCP120XS probe (50 mV/A). Each condition contains one uninterrupted 420 ms
recording of one training cycle. Times below cover the synchronized, profiled
phase, including host overhead; they are not kernel-only timings.

| Condition | Forward (ms) | Backward (ms) | Optimizer (ms) |
| --- | ---: | ---: | ---: |
| Memory-efficient SDPA, fresh baseline | 42.42 | 74.65 | 5.06 |
| PyTorch FlashAttention SDPA | 36.22 | 66.94 | 5.10 |
| Hugging Face eager attention | 50.70 | 77.11 | 5.07 |
| Attention branches bypassed | 17.51 | 22.62 | 3.38 |
| MLP branches bypassed | 35.14 | 60.33 | 3.04 |
| Both branches bypassed | 10.50 | 8.15 | 1.24 |

These are single captures, useful for interpreting waveform structure rather
than estimating a timing distribution. The probe measures the AC component of
current; its RMS is neither total GPU current nor DC power. Shorter phases can
have larger current fluctuations. Do not infer energy savings from RMS alone.

The timing overlay uses the existing independent pulse calibration transferred
to the same instrument/settings, with approximately ±100 µs reference
uncertainty. This run was not independently recalibrated. No waveform has been
shifted to make its peaks fit the phase labels.

## Controls and bypass semantics

- Qwen/Qwen3-0.6B, 28 decoder layers, batch 8, sequence length 512, BF16,
  fused AdamW at learning rate 1e-5; PyTorch 2.9.1+cu128 and Transformers 4.55.4.
- Same local checkpoint, seed 20260922, generated token batches, and one shared
  memory-efficient-attention optimizer warm-up. Each selected implementation
  then receives a forward/backward warm-up **without an optimizer update**.
  All measured conditions therefore start with the same weights and AdamW state.
- Efficient and flash select a single allowed PyTorch SDPA backend, so an
  unsupported request fails instead of silently falling back. The original
  baseline's trace used memory-efficient attention. Eager uses separate
  matrix-multiply and softmax operations.
- Flash uses `is_causal=True` with no explicit mask. This is limited to our
  unpadded, full-attention batch with no KV cache. A preflight changes future
  tokens and checks that prefix logits are unchanged; the observed maximum
  difference was zero. See the mask handling in `workload.py` before adapting
  this experiment to other input shapes or model configurations.
- A bypass skips the **entire residual branch**: its pre-normalization,
  attention or MLP computation, and residual addition. The residual stream
  passes through unchanged (`x → x`). Returning `x` from an attention module
  while retaining the outer addition would incorrectly produce `2x`.
- Embeddings, final normalization, vocabulary head, and loss remain active even
  when both branches are bypassed. AdamW updates only parameters with gradients,
  so bypasses also shorten the optimizer phase. Ablation losses are not expected
  to match the intact model.

All captures passed backend-operation counts, expected 28-or-0 GPU branch spans,
and gradient-presence checks. Bypassed branches received no gradients. The scope
reported no overflow, and CUDA work fit inside each acquisition window. Unit
tests independently check identity/gradient behavior, including skipped norms.

References: PyTorch [SDPA backend selection](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html),
the [SDPA tutorial](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html),
and Hugging Face's [attention interface](https://huggingface.co/docs/transformers/attention_interface).
