# ECOThinker V1 Code training policy

ECOThinker V1 Code keeps `Qwen/Qwen3.5-4B` as its base model. The objective is a free, open coding
assistant that can be trained on a Colab T4. The project does not claim equivalence with a closed
frontier model without task-matched, independently reproducible measurements.

## Curriculum

Stage 1 is response-only QLoRA SFT on 6,000 deterministically selected records. Approved sources
are recorded in `configs/ecothinker_code_t4.yaml`; every source must have an explicit commercial-use
license. Records are rejected when they contain secret-like strings, benchmark identifiers,
placeholders, refusals, unsupported schemas, or no detectable code/patch content.

Stage 2 uses up to 1,200 preference pairs. The chosen response is the admitted source answer. The
rejected response is produced by one deterministic bug mutation, such as changing a boundary
comparison. This creates a transparent training signal without calling a closed teacher model.
Generated negatives are training aids, not claims that every chosen answer is correct.

Each Colab session is capped and resumes from Google Drive. This accommodates the time limits of
free runtimes and makes interrupted training recoverable.

## Current-data policy

The target snapshot date is recorded in the configuration and final model card. Dataset revisions,
licenses, counts, rejection reasons, and hashes must be written into the release manifest. Facts and
library APIs that change after the snapshot remain a retrieval problem; fine-tuning is not presented
as a substitute for live documentation lookup.

The 2026-08-02 snapshot pins each Hugging Face source to an immutable commit SHA instead of a
moving `main` revision. Preparing the curriculum writes both those revisions and the final JSONL
SHA-256 into the adjacent report.

## Evaluation and contamination

HumanEval+ and MBPP+ are evaluation-only. Their identifiers and known benchmark markers are blocked
from training admission. Generated programs must be executed only in the EvalPlus container or an
equivalent isolated sandbox. The untouched base and final adapter use identical prompts, sampling,
timeouts, and hardware.

Public release requires both benchmark deltas to be non-negative, no security regression, a reviewed
model card, and the exact publication confirmation configured in the repository.
