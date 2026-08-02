# ECOThinker V1

[![Open ECOThinker V1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/manyZXZ/ECOThinker-V1/blob/main/notebooks/ECOThinker_V1_Training_Colab.ipynb)
[![CI](https://github.com/manyZXZ/ECOThinker-V1/actions/workflows/validate.yml/badge.svg)](https://github.com/manyZXZ/ECOThinker-V1/actions/workflows/validate.yml)

ECOThinker V1 is an open-source, reproducible Google Colab pipeline for specializing
`Qwen/Qwen3.5-4B` in climate, environmental literacy, energy efficiency, circular economy, and
sustainability conversations in Turkish and English.

> Development status: the repository and safety gates are implemented. The public model weights
> are not released until a licensed production dataset and comparative evaluation pass the release
> checklist.

## Why this base model?

Qwen3.5-4B is an Apache-2.0-licensed, post-trained 4B language model with a vision encoder. This
project performs text-only 4-bit QLoRA SFT and freezes the vision encoder, keeping the run practical
on a Google Colab T4 while retaining a path to a future multimodal release.

## Repository contents

```text
configs/       Versioned training configuration
data/          Small sample-only datasets for pipeline tests
docs/          Dataset contract and release procedure
model-card/    Hugging Face model-card template
notebooks/     Colab notebook plus reviewable percent-format source
scripts/       Dataset validation and notebook build tools
src/           Reusable validation utilities
tests/         Offline unit tests
```

## Colab workflow

Open `notebooks/ECOThinker_V1_Training_Colab.ipynb` in Google Colab and select a GPU runtime.
The default settings run a five-step smoke test using embedded sample data.

For a real run:

1. Put a Hugging Face write token in Colab Secrets as `HF_TOKEN`.
2. Set `HF_NAMESPACE` and a licensed `DATASET_ID`.
3. Set `SMOKE_TEST=False`.
4. Run the notebook from top to bottom.
5. Inspect the supervised-token preview and baseline/fine-tuned probes.
6. Stage the adapter and merged model privately.
7. Open the public-release gate only after the evaluation and model-card review.

Tokens are never stored in the notebook, repository, dataset, or checkpoint metadata.

## Dataset format

Training data use conversational JSONL:

```json
{
  "id": "example-001",
  "messages": [
    {"role": "system", "content": "You are ECOThinker V1..."},
    {"role": "user", "content": "Question"},
    {"role": "assistant", "content": "Ideal answer"}
  ],
  "metadata": {
    "language": "en",
    "source_id": "source-group",
    "license": "Apache-2.0"
  }
}
```

See [docs/DATASET.md](docs/DATASET.md) for the full admission contract.

The measured T4 pipeline run is documented in [docs/SMOKE_TEST.md](docs/SMOKE_TEST.md).

## Free coding edition

`ECOThinker_V1_Code_Colab.ipynb` keeps the same `Qwen3.5-4B` base and adds a resumable coding
curriculum for a free Colab T4. Its approved sources, per-session limits, preference stage, and
release thresholds are versioned in `configs/ecothinker_code_t4.yaml`. See
[docs/CODE_TRAINING.md](docs/CODE_TRAINING.md) for the data and evaluation policy.

The measured coding-pipeline T4 run is recorded in
[docs/CODE_SMOKE_TEST.md](docs/CODE_SMOKE_TEST.md).

[![Open the coding curriculum in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/manyZXZ/ECOThinker-V1/blob/main/notebooks/ECOThinker_V1_Code_Colab.ipynb)

## Local validation

The offline checks do not download model weights:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python scripts/validate_dataset.py data/sample_train.jsonl
python scripts/build_notebooks.py
ruff check .
pytest
```

## Publication safety

- Sample records carry `sample_only=true`; the notebook refuses to publish weights trained on them.
- Hugging Face publication starts in private repositories.
- Making weights public requires the exact confirmation `PUBLIC_RELEASE`.
- Training is response-only; the notebook audits token labels before the first optimization step.
- Data without a stated license are rejected.
- Secret-like strings and private-key headers are rejected.

## Planned artifacts

- `namespace/ECOThinker-V1-QLoRA`: lightweight adapter
- `namespace/ECOThinker-V1`: merged 16-bit model
- Evaluation report comparing the untouched base model and ECOThinker
- Optional GGUF release after independent conversion validation

## License and attribution

Repository code and authored sample data are licensed under Apache License 2.0. Model weights remain
subject to the base model and included-data licenses documented in the final model card.

- Base model: [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- Training runtime: [Unsloth](https://github.com/unslothai/unsloth)

See [NOTICE](NOTICE) and [LICENSE](LICENSE).
