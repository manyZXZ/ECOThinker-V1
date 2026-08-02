---
language:
- tr
- en
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.5-4B
tags:
- qwen3.5
- qlora
- sustainability
- climate
datasets:
- DATASET_ID_PENDING
---

# ECOThinker V1

ECOThinker V1 is a Turkish/English sustainability assistant fine-tuned from
`Qwen/Qwen3.5-4B` with text-only 4-bit QLoRA SFT. The Qwen3.5 vision encoder was frozen during V1
training.

> This model card is a release template. Replace all `PENDING` values and remove this notice before
> public publication.

## Intended use

- Environmental and climate literacy
- Energy-efficiency guidance
- Circular-economy and sustainability explanations
- Transparent, bounded interpretation of emissions information

The model is not a substitute for professional legal, financial, engineering, medical, or formal
assurance services.

## Training data

- Dataset: `DATASET_ID_PENDING`
- Dataset revision: `PENDING`
- Train / validation / test records: `PENDING`
- Languages and proportions: `PENDING`
- License and provenance report: `PENDING`
- Contamination and deduplication report: `PENDING`

## Training procedure

- Base model: `Qwen/Qwen3.5-4B`
- Method: text-only supervised fine-tuning with 4-bit QLoRA
- Vision encoder: frozen
- Trainable modules: language attention and MLP adapters
- Sequence length: `PENDING`
- LoRA rank / alpha: `PENDING`
- Learning rate: `PENDING`
- Epochs and effective batch size: `PENDING`
- GPU and software versions: `PENDING`
- Seed: `PENDING`

Only assistant-response tokens contributed to training loss. Sequence packing was disabled for the
Qwen3.5 hybrid linear-attention architecture.

## Evaluation

| Evaluation | Qwen3.5-4B base | ECOThinker V1 | Delta |
|---|---:|---:|---:|
| Domain correctness | PENDING | PENDING | PENDING |
| Instruction following | PENDING | PENDING | PENDING |
| Unsupported certainty | PENDING | PENDING | PENDING |
| Turkish quality | PENDING | PENDING | PENDING |
| General capability regression | PENDING | PENDING | PENDING |

Evaluation prompts, revisions, scoring rules, and raw anonymized results: `PENDING`.

## Limitations

- The model can produce incorrect, outdated, or fabricated statements.
- Fine-tuning cannot guarantee factuality or regulatory compliance.
- Quantitative results depend on boundaries, activity data, units, and emission factors.
- The model should disclose uncertainty but may fail to do so.
- Text-only fine-tuning does not establish the quality of image or video outputs.

## Attribution

ECOThinker V1 is derived from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
See the base model card and Qwen citation guidance for upstream details.

