# ECOThinker V1 Code T4 smoke test

The coding curriculum notebook was executed on 2026-08-02 from immutable commit `eb10f54` in a
free Google Colab runtime. This validates the pipeline and memory fit; it is not a model-quality
benchmark and its sample-only adapter must not be published.

## Runtime and configuration

- GPU: Tesla T4, 14.56 GiB
- Base/training model: `unsloth/Qwen3.5-4B`
- Quantization: 4-bit
- Sequence length: 1,024
- LoRA rank/alpha: 32/64 with rsLoRA
- Trainable parameters: 64,929,792 of 4,604,195,328 (1.41%)
- Vision layers: frozen
- Gradient accumulation: 8
- Optimization steps: 3
- Sample records: 4 (3 train, 1 validation)

## Safety checks observed

- Missing `HF_TOKEN` left publication disabled.
- Google Drive was disabled for this disposable run.
- Response-only supervision preview contained the assistant code and not the user prompt.
- The adapter and three checkpoints saved successfully under the ephemeral runtime directory.
- No traceback, CUDA out-of-memory error, or benchmark publication occurred.

## Measured smoke metrics

- Runtime: 343.7961 seconds
- Training loss: 0.7119007209936777
- Step-3 loss: 0.238369
- Validation loss: 1.005006
- Train samples/second: 0.070
- Train steps/second: 0.009

These numbers are useful only for detecting pipeline regressions. The public release gate still
requires licensed production training followed by same-settings HumanEval+ and MBPP+ comparisons
against the untouched `Qwen/Qwen3.5-4B` base.
