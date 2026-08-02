# %% [markdown]
# # ECOThinker V1 Code — free T4 curriculum
#
# This notebook keeps `Qwen3.5-4B` as the base model and improves coding behavior in resumable
# free-Colab sessions. It prepares only approved public datasets, performs response-only QLoRA,
# writes checkpoints to Google Drive, and blocks publication until evaluation evidence exists.

# %%
# @title 1. Session configuration
MODEL_NAME = "unsloth/Qwen3.5-4B"  # @param {type:"string"}
HF_NAMESPACE = ""  # @param {type:"string"}
SMOKE_TEST = True  # @param {type:"boolean"}
USE_DRIVE = True  # @param {type:"boolean"}
SESSION_STEPS = 125  # @param {type:"integer"}
MAX_SEQUENCE_LENGTH = 1024  # @param {type:"integer"}
LORA_R = 32  # @param {type:"integer"}
LORA_ALPHA = 64  # @param {type:"integer"}
LEARNING_RATE = 0.00008  # @param {type:"number"}
SEED = 3407  # @param {type:"integer"}
INSTALL_FAST_KERNELS = True  # @param {type:"boolean"}

ADAPTER_REPO_ID = f"{HF_NAMESPACE}/ECOThinker-V1-Code-QLoRA" if HF_NAMESPACE else ""
assert 1 <= SESSION_STEPS <= 500
assert 512 <= MAX_SEQUENCE_LENGTH <= 2048
assert LORA_ALPHA >= LORA_R

# %%
# @title 2. Install the pinned runtime
import importlib.util
import os
import subprocess
import sys


def install(args):
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "-qqq", *args])


subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"])
if importlib.util.find_spec("unsloth") is None:
    install(
        [
            "torch==2.8.0",
            "triton>=3.3.0",
            "torchvision",
            "bitsandbytes",
            "xformers==0.0.32.post2",
            "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo",
            "unsloth[base] @ git+https://github.com/unslothai/unsloth",
        ]
    )
install(
    [
        "tokenizers>=0.22.0,<=0.23.0",
        "trl==0.22.2",
        "transformers==5.2.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.34.0",
        "accelerate>=1.6.0",
        "PyYAML==6.0.2",
    ]
)
if INSTALL_FAST_KERNELS:
    try:
        install(["--no-build-isolation", "flash-linear-attention", "causal_conv1d==1.6.0"])
    except subprocess.CalledProcessError:
        print("Optional fast kernels were unavailable; continuing with the safe fallback.")

# %%
# @title 3. Verify T4, authenticate, and mount durable storage
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, login

if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > T4 GPU")
gpu = torch.cuda.get_device_properties(0)
gpu_gib = gpu.total_memory / 1024**3
if gpu_gib < 14:
    raise RuntimeError("This notebook requires approximately 14 GiB GPU memory")
if torch.cuda.get_device_capability(0)[0] < 8:
    os.environ["FLA_TILELANG"] = "0"
print({"gpu": gpu.name, "vram_gib": round(gpu_gib, 2)})

HF_TOKEN = None
try:
    from google.colab import userdata

    HF_TOKEN = userdata.get("HF_TOKEN")
except (ImportError, KeyError):
    pass
except Exception as exc:
    if exc.__class__.__name__ not in {"SecretNotFoundError", "NotebookAccessError"}:
        raise

if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
    hf_identity = HfApi(token=HF_TOKEN).whoami()
    if not HF_NAMESPACE:
        HF_NAMESPACE = hf_identity["name"]
        ADAPTER_REPO_ID = f"{HF_NAMESPACE}/ECOThinker-V1-Code-QLoRA"
    print("Hugging Face:", hf_identity["name"])
else:
    print("HF_TOKEN is absent; training is enabled and publication is disabled.")

if USE_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    RUN_ROOT = Path("/content/drive/MyDrive/ECOThinker-V1-Code")
else:
    RUN_ROOT = Path("/content/ECOThinker-V1-Code")
CHECKPOINT_DIR = RUN_ROOT / "checkpoints"
ADAPTER_DIR = RUN_ROOT / "adapter"
DATA_DIR = RUN_ROOT / "data"
EVAL_DIR = RUN_ROOT / "evaluation"
for path in (CHECKPOINT_DIR, ADAPTER_DIR, DATA_DIR, EVAL_DIR):
    path.mkdir(parents=True, exist_ok=True)
print("Artifacts:", RUN_ROOT)

# %%
# @title 4. Fetch the versioned project and prepare the licensed curriculum
PROJECT_DIR = Path("/content/ECOThinker-V1-source")
if not PROJECT_DIR.exists():
    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth=1",
            "https://github.com/manyZXZ/ECOThinker-V1.git",
            str(PROJECT_DIR),
        ]
    )
else:
    subprocess.check_call(["git", "-C", str(PROJECT_DIR), "pull", "--ff-only"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(PROJECT_DIR)])
project_src = str(PROJECT_DIR / "src")
if project_src not in sys.path:
    sys.path.insert(0, project_src)

CODE_DATASET = DATA_DIR / "code_train.jsonl"
if SMOKE_TEST:
    from ecothinker.code_data import normalize_code_row

    raw_smoke = [
        {
            "question": "Write a typed Python function that returns unique values in input order.",
            "answer": "```python\ndef unique(values: list[int]) -> list[int]:\n    return list(dict.fromkeys(values))\n```",
        },
        {
            "question": "Fix this function and explain the boundary: def clamp(x, low, high): return max(low, min(x, high))",
            "answer": "```python\ndef clamp(x: float, low: float, high: float) -> float:\n    if low > high:\n        raise ValueError('low must not exceed high')\n    return max(low, min(x, high))\n```\nBoth endpoints are inclusive.",
        },
        {
            "question": "Write a pytest test for a function add(a, b). Include a negative value.",
            "answer": "```python\ndef test_add_handles_negative_value():\n    assert add(-2, 5) == 3\n```",
        },
        {
            "question": "Review this SQL idea: concatenate user input into a SELECT statement.",
            "answer": "Do not concatenate untrusted input. Use a parameterized query:\n```python\ncursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))\n```",
        },
    ]
    smoke_records = [
        normalize_code_row(row, "glaiveai/glaive-code-assistant-v3", index)
        for index, row in enumerate(raw_smoke)
    ]
    with CODE_DATASET.open("w", encoding="utf-8") as handle:
        for record in smoke_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
else:
    subprocess.check_call(
        [
            sys.executable,
            str(PROJECT_DIR / "scripts/prepare_code_dataset.py"),
            "--config",
            str(PROJECT_DIR / "configs/ecothinker_code_t4.yaml"),
            "--output",
            str(CODE_DATASET),
        ],
        cwd=PROJECT_DIR,
    )

# %%
# @title 5. Load and split without benchmark leakage
from datasets import Dataset

rows = [json.loads(line) for line in CODE_DATASET.read_text(encoding="utf-8").splitlines() if line]
if len(rows) < (4 if SMOKE_TEST else 1000):
    raise RuntimeError("Too few admitted code records")


def split_bucket(record):
    import hashlib

    return int(hashlib.sha256(record["id"].encode()).hexdigest()[:8], 16) % 100


train_rows = [row for row in rows if split_bucket(row) < 97]
eval_rows = [row for row in rows if split_bucket(row) >= 97]
if SMOKE_TEST:
    train_rows, eval_rows = rows[:3], rows[3:]
train_dataset = Dataset.from_list(train_rows)
eval_dataset = Dataset.from_list(eval_rows)
print({"train": len(train_dataset), "eval": len(eval_dataset)})

# %%
# @title 6. Load Qwen3.5-4B and attach code LoRA
from unsloth import FastVisionModel

model, processor = FastVisionModel.from_pretrained(
    model_name=MODEL_NAME,
    load_in_4bit=True,
    dtype=torch.float16,
    use_gradient_checkpointing="unsloth",
)
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    bias="none",
    random_state=SEED,
    use_rslora=True,
    loftq_config=None,
)
model.print_trainable_parameters()

# %%
# @title 7. Audit response-only supervision
from unsloth.trainer import UnslothVisionDataCollator

collator = UnslothVisionDataCollator(
    model,
    processor,
    train_on_responses_only=True,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
audit = collator([train_dataset[0]])
labels = audit["labels"][0]
supervised = labels.ne(-100)
if supervised.sum().item() == 0 or supervised.sum().item() == labels.numel():
    raise RuntimeError("Response-only mask audit failed")
preview = processor.decode(audit["input_ids"][0][supervised], skip_special_tokens=False)
print("Supervised preview:\n", preview[:1200])

# %%
# @title 8. Configure one resumable free-Colab session
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

last_checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR))
completed_steps = int(last_checkpoint.rsplit("-", 1)[-1]) if last_checkpoint else 0
session_steps = 3 if SMOKE_TEST else SESSION_STEPS
target_steps = completed_steps + session_steps
training_args = SFTConfig(
    output_dir=str(CHECKPOINT_DIR),
    max_steps=target_steps,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=max(1, session_steps // 20),
    weight_decay=0.01,
    optim="adamw_8bit",
    logging_steps=1 if SMOKE_TEST else 5,
    save_steps=1 if SMOKE_TEST else 25,
    eval_strategy="steps",
    eval_steps=target_steps,
    save_total_limit=3,
    report_to="none",
    seed=SEED,
    max_length=MAX_SEQUENCE_LENGTH,
    dataset_num_proc=1,
    packing=False,
    fp16=False,
    bf16=False,
    remove_unused_columns=False,
)
trainer = SFTTrainer(
    model=model,
    processing_class=processor,
    data_collator=collator,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
)
print({"resume": last_checkpoint, "completed_steps": completed_steps, "target_steps": target_steps})

# %%
# @title 9. Train this session and save the adapter
result = trainer.train(resume_from_checkpoint=last_checkpoint)
trainer.save_model(str(ADAPTER_DIR))
processor.save_pretrained(str(ADAPTER_DIR))
metrics = {key: float(value) if hasattr(value, "item") else value for key, value in result.metrics.items()}
(RUN_ROOT / f"metrics-step-{target_steps}.json").write_text(
    json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
)
print(metrics)

# %% [markdown]
# ## Publication gate
#
# Benchmark generation and execution are handled separately with EvalPlus. This cell only stages
# the adapter privately and refuses sample data. A public release must include base-vs-adapter scores.

# %%
# @title 10. Push adapter to private Hugging Face staging
PUSH_PRIVATE = False  # @param {type:"boolean"}
BENCHMARK_REPORT = ""  # @param {type:"string"}

if PUSH_PRIVATE:
    if SMOKE_TEST:
        raise RuntimeError("Sample-only smoke adapters cannot be published")
    if not HF_TOKEN or not ADAPTER_REPO_ID:
        raise RuntimeError("Set HF_TOKEN in Colab Secrets and enter HF_NAMESPACE")
    if not BENCHMARK_REPORT or not Path(BENCHMARK_REPORT).exists():
        raise RuntimeError("A base-vs-adapter benchmark report is required")
    subprocess.check_call(
        [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "check_code_release.py"),
            BENCHMARK_REPORT,
        ]
    )
    api = HfApi(token=HF_TOKEN)
    api.create_repo(ADAPTER_REPO_ID, repo_type="model", private=True, exist_ok=True)
    model.push_to_hub(ADAPTER_REPO_ID, token=HF_TOKEN, private=True)
    processor.push_to_hub(ADAPTER_REPO_ID, token=HF_TOKEN, private=True)
    api.upload_file(
        path_or_fileobj=BENCHMARK_REPORT,
        path_in_repo="evaluation/benchmark.json",
        repo_id=ADAPTER_REPO_ID,
        repo_type="model",
    )
    print("Private staging:", ADAPTER_REPO_ID)
