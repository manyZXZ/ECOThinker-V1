# Colab T4 smoke test

Date: 2026-08-02

This report records a pipeline validation run. It is not a model-quality evaluation and does not
authorize a public weights release.

## Environment

- GPU: NVIDIA Tesla T4, 14.56 GiB VRAM
- Base checkpoint: `unsloth/Qwen3.5-4B`
- Quantization: 4-bit QLoRA
- Vision encoder: frozen
- Trainable parameters: 32,464,896 of 4,571,730,432 (0.71%)
- Smoke data: 6 training and 2 evaluation records, all marked `sample_only=true`
- Effective batch size: 4
- Optimization steps: 5

## Result

- Training runtime: 329.40 seconds
- Training loss at step 5: 1.710127
- Validation loss at step 5: 2.868706
- Adapter and processor artifacts saved successfully in the Colab runtime
- Response-only mask audit passed: system and user tokens were excluded from loss

The first environment setup took roughly 17 minutes and the initial model materialization took
roughly 7 minutes. These are cold-start measurements and are not representative of a warm Colab
runtime.

## Issues found and fixed

1. A missing optional Colab secret raised `SecretNotFoundError` instead of `KeyError`. The notebook
   now treats a missing or inaccessible `HF_TOKEN` as a publication-only limitation.
2. Smoke-test probes originally allowed 384 output tokens each. The smoke path now uses 96 while
   production evaluation retains 384.
3. Transformers 5.2 ignored `enable_thinking` when passed to the multimodal processor. The
   inference helper now applies the switch through Qwen's tokenizer chat template, then invokes
   the processor on the rendered text.

## Probe observations

The smoke adapter correctly rejected an impossible request to calculate a company's exact annual
total emissions from one electricity bill and advised against littering a biodegradable product.
However, it also produced unsupported percentages and imprecise electrical terminology. The first
identity answer described ECOThinker as a platform rather than consistently as an assistant.

These failures are expected with a tiny authored pipeline dataset, but they are release blockers.
A production run needs a larger licensed corpus, hard-negative examples, source-grounded climate
answers, and an independent evaluation set before public weights are considered.

