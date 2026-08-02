# Dataset contract

ECOThinker uses UTF-8 JSON Lines. Every line is one conversation with `id`, `messages`, and
`metadata` fields. The final message must be an assistant response.

```json
{
  "id": "unique-id",
  "messages": [
    {"role": "system", "content": "Optional policy or persona"},
    {"role": "user", "content": "Question"},
    {"role": "assistant", "content": "Ideal answer"}
  ],
  "metadata": {
    "language": "tr",
    "source_id": "document-or-source-group",
    "license": "SPDX identifier or documented permission"
  }
}
```

String content is normalized into Qwen3.5 content items. Multimodal content items are reserved for
a later release; V1 trains text only and keeps the vision encoder frozen.

## Admission gates

- A traceable source and usable license are required.
- Secrets, credentials, private keys, and personal data are rejected.
- Exact duplicates are removed; semantic duplicate detection belongs in the production pipeline.
- Records from the same `source_id` stay in the same split to reduce leakage.
- `sample_only=true` data may validate the pipeline but may never be publicly released as a model.
- Evaluation records are immutable after the first baseline run.

Validate a file with:

```bash
python scripts/validate_dataset.py data/sample_train.jsonl
```

