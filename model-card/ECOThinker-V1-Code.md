---
base_model: Qwen/Qwen3.5-4B
library_name: transformers
license: apache-2.0
pipeline_tag: text-generation
tags:
  - qwen3.5
  - code
  - qlora
  - colab
  - ecothinker
---

# ECOThinker V1 Code

ECOThinker V1 Code is a coding-specialized QLoRA adapter for `Qwen/Qwen3.5-4B`. It is designed
to be reproducible in resumable sessions on a free Google Colab T4. This card is a release
template: bracketed benchmark values must be replaced by measured results before publication.

## Training snapshot

- Snapshot date: 2026-08-02
- Base model: `Qwen/Qwen3.5-4B`
- Method: response-only 4-bit QLoRA SFT
- Vision encoder: frozen
- Maximum sequence length: 1,024 tokens
- Curriculum size: up to 6,000 admitted code records
- Dataset manifest SHA-256: `[DATASET_SHA256]`

The immutable dataset revisions and their licenses are recorded in
`configs/ecothinker_code_t4.yaml` in the source repository.

## Evaluation

| Suite | Base pass@1 | Adapter pass@1 | Delta |
|---|---:|---:|---:|
| HumanEval+ | `[BASE]` | `[ADAPTER]` | `[DELTA]` |
| MBPP+ | `[BASE]` | `[ADAPTER]` | `[DELTA]` |

Generated programs must be executed in an isolated EvalPlus container or an equivalent sandbox.
The release script blocks publication if either measured adapter score is below the untouched base.

## Intended use

The model is intended for code explanation, drafting, repair suggestions, tests, and small software
tasks. Users must review outputs, run tests, and apply normal security controls before deployment.

## Limitations

This is a 4B open model and is not claimed to match a closed frontier model. It may produce subtly
incorrect or insecure code, fabricate APIs, or use information that became stale after the snapshot.
Fine-tuning is not a substitute for retrieval from current official documentation. It must not be
used to execute untrusted code outside a sandbox or make high-impact decisions without review.

## Reproducibility and source

Training configuration, dataset admission code, Colab notebook, tests, and release gate are public
at `https://github.com/manyZXZ/ECOThinker-V1` under Apache-2.0. Model and dataset licenses continue
to apply to derived artifacts.
