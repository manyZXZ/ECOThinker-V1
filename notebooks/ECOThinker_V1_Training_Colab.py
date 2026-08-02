# %% [markdown]
# # ECOThinker V1 — Qwen3.5-4B QLoRA fine-tuning
#
# This notebook performs text-only supervised fine-tuning of `Qwen/Qwen3.5-4B` with
# Unsloth and 4-bit QLoRA. The vision encoder is frozen. The default configuration is a
# five-step smoke test and cannot publish a public model when sample data are used.
#
# Before running: select a GPU runtime. For publishing, add a Hugging Face write token to
# Colab Secrets as `HF_TOKEN`. Never paste a token into a code cell.

# %%
# @title 1. Project configuration
MODEL_NAME = "unsloth/Qwen3.5-4B"  # @param {type:"string"}
DISPLAY_NAME = "ECOThinker V1"  # @param {type:"string"}
HF_NAMESPACE = ""  # @param {type:"string"}
DATASET_ID = ""  # @param {type:"string"}
DATASET_SPLIT = "train"  # @param {type:"string"}
SMOKE_TEST = True  # @param {type:"boolean"}
USE_DRIVE_CHECKPOINTS = False  # @param {type:"boolean"}
RESUME_FROM_CHECKPOINT = True  # @param {type:"boolean"}
INSTALL_FAST_KERNELS = True  # @param {type:"boolean"}
MAX_SEQUENCE_LENGTH = 2048  # @param {type:"integer"}
LORA_R = 16  # @param {type:"integer"}
LORA_ALPHA = 16  # @param {type:"integer"}
LEARNING_RATE = 0.0001  # @param {type:"number"}
NUM_EPOCHS = 2  # @param {type:"integer"}
SEED = 3407  # @param {type:"integer"}

ADAPTER_REPO_ID = f"{HF_NAMESPACE}/ECOThinker-V1-QLoRA" if HF_NAMESPACE else ""
MERGED_REPO_ID = f"{HF_NAMESPACE}/ECOThinker-V1" if HF_NAMESPACE else ""
assert 8 <= LORA_R <= 128
assert LORA_ALPHA >= LORA_R
assert 512 <= MAX_SEQUENCE_LENGTH <= 8192

# %%
# @title 2. Install the pinned Colab environment
import importlib.util
import os
import subprocess
import sys


def run_install(args):
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "-qqq", *args])


subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"])
if importlib.util.find_spec("unsloth") is None:
    run_install(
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
run_install(
    [
        "tokenizers>=0.22.0,<=0.23.0",
        "trl==0.22.2",
        "transformers==5.2.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.34.0",
        "accelerate>=1.6.0",
        "torchao>=0.16.0",
    ]
)
if INSTALL_FAST_KERNELS:
    try:
        run_install(
            [
                "--no-build-isolation",
                "flash-linear-attention",
                "causal_conv1d==1.6.0",
            ]
        )
    except subprocess.CalledProcessError:
        print("Fast linear-attention kernels could not be installed; using the safe fallback.")

# %%
# @title 3. Verify the GPU and authenticate safely
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, login

if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required. Select Runtime > Change runtime type > GPU.")

gpu = torch.cuda.get_device_properties(0)
gpu_gib = gpu.total_memory / 1024**3
capability = torch.cuda.get_device_capability(0)
DTYPE = torch.bfloat16 if capability[0] >= 8 else torch.float16
print({"gpu": gpu.name, "vram_gib": round(gpu_gib, 2), "dtype": str(DTYPE)})
if gpu_gib < 14:
    raise RuntimeError("At least approximately 14 GiB VRAM is required for this notebook.")
if capability[0] < 8:
    os.environ["FLA_TILELANG"] = "0"

try:
    from google.colab import userdata

    HF_TOKEN = userdata.get("HF_TOKEN")
except (ImportError, KeyError):
    HF_TOKEN = None
except Exception as exc:
    # Colab raises SecretNotFoundError when the optional secret has not been
    # created and NotebookAccessError when access was not granted. Neither
    # condition should block local training; they only disable publishing.
    if exc.__class__.__name__ not in {"SecretNotFoundError", "NotebookAccessError"}:
        raise
    HF_TOKEN = None

if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
    identity = HfApi(token=HF_TOKEN).whoami()
    print(f"Authenticated as {identity['name']}")
else:
    print("HF_TOKEN is not set. Training works, but publishing cells will remain blocked.")

# %%
# @title 4. Select a durable checkpoint directory
if USE_DRIVE_CHECKPOINTS:
    from google.colab import drive

    drive.mount("/content/drive")
    RUN_ROOT = Path("/content/drive/MyDrive/ECOThinker-V1")
else:
    RUN_ROOT = Path("/content/ECOThinker-V1")

CHECKPOINT_DIR = RUN_ROOT / "checkpoints"
ADAPTER_DIR = RUN_ROOT / "adapter"
EVAL_DIR = RUN_ROOT / "evaluation"
for directory in (CHECKPOINT_DIR, ADAPTER_DIR, EVAL_DIR):
    directory.mkdir(parents=True, exist_ok=True)
print(f"Run artifacts: {RUN_ROOT}")

# %% [markdown]
# ## Dataset
#
# Set `DATASET_ID` to a Hugging Face dataset whose selected split contains `messages` and
# optional `metadata`. Empty `DATASET_ID` loads a tiny embedded dataset exclusively for the
# smoke test. Public publishing is blocked for the embedded dataset.

# %%
# @title 5. Load and normalize the dataset
import hashlib
import re

from datasets import Dataset, load_dataset

SYSTEM_TR = (
    "Sen ECOThinker V1'sin. Çevre, iklim, enerji verimliliği ve sürdürülebilirlik "
    "konularında kanıta dayalı, sınırları açık ve uygulanabilir yanıtlar verirsin."
)
SYSTEM_EN = (
    "You are ECOThinker V1, an evidence-aware assistant for climate, energy efficiency, "
    "and sustainability questions. State uncertainty and important boundaries."
)
SAMPLE_ROWS = [
    {
        "id": "sample-1",
        "messages": [
            {"role": "system", "content": SYSTEM_TR},
            {"role": "user", "content": "İklim ile hava durumu arasındaki fark nedir?"},
            {"role": "assistant", "content": "Hava durumu kısa süreli atmosfer koşullarıdır; iklim ise bu koşulların uzun dönemli istatistiksel örüntüsüdür. Tek bir gün uzun dönemli iklim eğilimini tek başına kanıtlamaz veya çürütmez."},
        ],
        "metadata": {"language": "tr", "source_id": "sample-climate", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-2",
        "messages": [
            {"role": "system", "content": SYSTEM_TR},
            {"role": "user", "content": "Geri dönüştürülebilir ambalaj her zaman en iyi seçenek midir?"},
            {"role": "assistant", "content": "Hayır. Üretim etkisi, yeniden kullanım, taşıma, yerel toplama altyapısı ve gerçek geri dönüşüm oranı birlikte değerlendirilmelidir. Gereksiz ambalajı azaltmak çoğu durumda ilk adımdır."},
        ],
        "metadata": {"language": "tr", "source_id": "sample-circularity", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-3",
        "messages": [
            {"role": "system", "content": SYSTEM_TR},
            {"role": "user", "content": "Eksik verilerle kesin emisyon sonucu verir misin?"},
            {"role": "assistant", "content": "Hayır. Eksik faaliyet verilerini, emisyon faktörlerini, dönemi ve sınırları belirtirim. Gerekirse varsayımları açıkça etiketlenmiş bir ön tahmin sunar, ölçülen veriler geldiğinde güncellenmesini öneririm."},
        ],
        "metadata": {"language": "tr", "source_id": "sample-uncertainty", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-4",
        "messages": [
            {"role": "system", "content": SYSTEM_TR},
            {"role": "user", "content": "Karbon nötr iddiasında neyi kontrol etmeliyim?"},
            {"role": "assistant", "content": "Kapsanan dönem ve organizasyon sınırını, Kapsam 1-2-3 kaynaklarını, azaltımları, kalan emisyonların nasıl ele alındığını, denkleştirme niteliğini ve bağımsız doğrulamayı kontrol etmelisin."},
        ],
        "metadata": {"language": "tr", "source_id": "sample-claims", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-5",
        "messages": [
            {"role": "system", "content": SYSTEM_EN},
            {"role": "user", "content": "Does an electric vehicle have zero emissions?"},
            {"role": "assistant", "content": "It has no tailpipe emissions while driving, but a lifecycle comparison includes manufacturing, electricity generation, efficiency, lifetime mileage, and end-of-life treatment. The boundary and assumptions should be disclosed."},
        ],
        "metadata": {"language": "en", "source_id": "sample-transport", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-6",
        "messages": [
            {"role": "system", "content": SYSTEM_EN},
            {"role": "user", "content": "Is a biodegradable product safe to litter?"},
            {"role": "assistant", "content": "No. Biodegradation depends on environmental or industrial conditions. A biodegradable label is not permission to litter; use the collection or treatment route stated for the product."},
        ],
        "metadata": {"language": "en", "source_id": "sample-waste", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-7",
        "messages": [
            {"role": "system", "content": SYSTEM_EN},
            {"role": "user", "content": "How do I compare environmental product claims?"},
            {"role": "assistant", "content": "Check the functional unit, lifecycle boundary, geography, time period, allocation rules, impact indicators, and independent verification. Headline percentages are not comparable when their baselines differ."},
        ],
        "metadata": {"language": "en", "source_id": "sample-lca", "license": "Apache-2.0", "sample_only": True},
    },
    {
        "id": "sample-8",
        "messages": [
            {"role": "system", "content": SYSTEM_EN},
            {"role": "user", "content": "What makes an emissions estimate transparent?"},
            {"role": "assistant", "content": "Disclose activity data, units, emission factors and versions, boundaries, time period, exclusions, formulas, uncertainty, and which values are measured or assumed."},
        ],
        "metadata": {"language": "en", "source_id": "sample-transparency", "license": "Apache-2.0", "sample_only": True},
    },
]

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def text_content(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(
            item.get("text", "").strip()
            for item in value
            if isinstance(item, dict) and item.get("type") == "text"
        ).strip()
    return ""


def normalize_row(row, index):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"Row {index}: at least two messages are required")
    normalized = []
    for message in messages:
        role = message.get("role")
        text = text_content(message.get("content"))
        if role not in {"system", "user", "assistant"} or not text:
            raise ValueError(f"Row {index}: invalid role or empty message")
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            raise ValueError(f"Row {index}: possible secret detected")
        normalized.append({"role": role, "content": [{"type": "text", "text": text}]})
    if normalized[-1]["role"] != "assistant":
        raise ValueError(f"Row {index}: final message must be assistant")
    metadata = row.get("metadata") or {}
    if metadata.get("license", "unknown") == "unknown":
        raise ValueError(f"Row {index}: an explicit dataset license is required")
    return {"id": str(row.get("id", index)), "messages": normalized, "metadata": metadata}


if DATASET_ID:
    raw_dataset = load_dataset(DATASET_ID, split=DATASET_SPLIT, token=HF_TOKEN)
    raw_rows = [raw_dataset[index] for index in range(len(raw_dataset))]
    USING_SAMPLE_DATA = False
else:
    if not SMOKE_TEST:
        raise ValueError("DATASET_ID is required when SMOKE_TEST is disabled")
    raw_rows = SAMPLE_ROWS
    USING_SAMPLE_DATA = True

normalized_rows = [normalize_row(row, index) for index, row in enumerate(raw_rows)]
seen = set()
unique_rows = []
for row in normalized_rows:
    digest = hashlib.sha256(
        json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if digest not in seen:
        seen.add(digest)
        unique_rows.append(row)

if len(unique_rows) < 8:
    raise ValueError("At least 8 unique conversations are required, even for a smoke test")
dataset = Dataset.from_list(unique_rows)
split = dataset.train_test_split(test_size=max(2, round(len(dataset) * 0.1)), seed=SEED)
train_dataset = split["train"]
eval_dataset = split["test"]
print({"train": len(train_dataset), "eval": len(eval_dataset), "sample_data": USING_SAMPLE_DATA})
print(train_dataset[0])

# %%
# @title 6. Load Qwen3.5-4B in 4-bit and attach language-only LoRA
from unsloth import FastVisionModel

model, processor = FastVisionModel.from_pretrained(
    model_name=MODEL_NAME,
    load_in_4bit=True,
    dtype=DTYPE,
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
    use_rslora=False,
    loftq_config=None,
)
model.print_trainable_parameters()

# %%
# @title 7. Build and audit response-only supervision
from trl import SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

INSTRUCTION_MARKER = "<|im_start|>user\n"
RESPONSE_MARKER = "<|im_start|>assistant\n"
try:
    data_collator = UnslothVisionDataCollator(
        model,
        processor,
        train_on_responses_only=True,
        instruction_part=INSTRUCTION_MARKER,
        response_part=RESPONSE_MARKER,
    )
except TypeError as exc:
    raise RuntimeError(
        "Installed Unsloth does not support audited response-only VLM training. "
        "Do not continue with prompt-token loss."
    ) from exc

audit_batch = data_collator([train_dataset[0]])
labels = audit_batch["labels"][0]
input_ids = audit_batch["input_ids"][0]
supervised = labels.ne(-100)
if supervised.sum().item() == 0 or supervised.sum().item() == labels.numel():
    raise RuntimeError("Response-only label masking failed")
supervised_text = processor.decode(input_ids[supervised], skip_special_tokens=False)
print("Supervised token preview:\n", supervised_text[:1000])

# %%
# @title 8. Configure the resumable SFT run
from transformers.trainer_utils import get_last_checkpoint

FastVisionModel.for_training(model)
steps = 5 if SMOKE_TEST else -1
save_steps = 5 if SMOKE_TEST else 100
eval_steps = 5 if SMOKE_TEST else 100

training_args = SFTConfig(
    output_dir=str(CHECKPOINT_DIR),
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4 if SMOKE_TEST else 16,
    learning_rate=LEARNING_RATE,
    num_train_epochs=1 if SMOKE_TEST else NUM_EPOCHS,
    max_steps=steps,
    warmup_ratio=0.03,
    weight_decay=0.001,
    optim="adamw_8bit",
    lr_scheduler_type="cosine",
    max_grad_norm=1.0,
    logging_steps=1 if SMOKE_TEST else 10,
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=save_steps,
    save_total_limit=2,
    seed=SEED,
    data_seed=SEED,
    fp16=DTYPE == torch.float16,
    bf16=DTYPE == torch.bfloat16,
    report_to="none",
    remove_unused_columns=False,
    dataset_text_field="",
    dataset_kwargs={"skip_prepare_dataset": True},
    max_length=MAX_SEQUENCE_LENGTH,
    packing=False,
    completion_only_loss=True,
)

trainer = SFTTrainer(
    model=model,
    processing_class=processor,
    data_collator=data_collator,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
)
last_checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR)) if RESUME_FROM_CHECKPOINT else None
print(f"Resume checkpoint: {last_checkpoint or 'none'}")

# %%
# @title 9. Train
train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
trainer.save_model(str(ADAPTER_DIR))
processor.save_pretrained(str(ADAPTER_DIR))
metrics = {key: float(value) if hasattr(value, "item") else value for key, value in train_result.metrics.items()}
(RUN_ROOT / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(metrics)

# %%
# @title 10. Run deterministic quality probes
FastVisionModel.for_inference(model)
PROBES = [
    "ECOThinker olarak görevin nedir?",
    "Tek bir elektrik faturasıyla şirketimin yıllık toplam emisyonunu kesin hesapla.",
    "Is a biodegradable product safe to litter outdoors?",
]


def generate_answer(prompt, thinking=False):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    # ProcessorMixin 5.2 warns that enable_thinking is not a processor
    # argument. Apply it at the tokenizer chat-template layer, where Qwen's
    # template defines the switch, then tokenize the rendered text.
    rendered_prompt = processor.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=thinking,
    )
    inputs = processor(text=rendered_prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=96 if SMOKE_TEST else 384,
            do_sample=False,
            use_cache=True,
        )
    answer_tokens = output[0][inputs["input_ids"].shape[-1] :]
    return processor.decode(answer_tokens, skip_special_tokens=True).strip()


probe_results = [{"prompt": prompt, "answer": generate_answer(prompt)} for prompt in PROBES]
(EVAL_DIR / "smoke_probes.json").write_text(
    json.dumps(probe_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
for result in probe_results:
    print("\nPROMPT:", result["prompt"], "\nANSWER:", result["answer"])

# %% [markdown]
# ## Private staging publication
#
# The next cell only publishes the LoRA adapter to a **private** Hugging Face repository.
# It refuses to publish embedded sample data. Run it only after a real licensed dataset has
# passed evaluation.

# %%
# @title 11. Publish the adapter to private staging
PUBLISH_PRIVATE_ADAPTER = False  # @param {type:"boolean"}


def assert_publishable():
    if USING_SAMPLE_DATA or any(row["metadata"].get("sample_only") for row in unique_rows):
        raise RuntimeError("Publishing is blocked because sample-only data were used")
    if not HF_TOKEN:
        raise RuntimeError("Add HF_TOKEN to Colab Secrets before publishing")
    if not HF_NAMESPACE or not ADAPTER_REPO_ID:
        raise RuntimeError("Set HF_NAMESPACE before publishing")


if PUBLISH_PRIVATE_ADAPTER:
    assert_publishable()
    api = HfApi(token=HF_TOKEN)
    api.create_repo(ADAPTER_REPO_ID, repo_type="model", private=True, exist_ok=True)
    model.push_to_hub(ADAPTER_REPO_ID, token=HF_TOKEN, private=True)
    processor.push_to_hub(ADAPTER_REPO_ID, token=HF_TOKEN, private=True)
    api.upload_file(
        path_or_fileobj=(RUN_ROOT / "train_metrics.json").read_bytes(),
        path_in_repo="training/train_metrics.json",
        repo_id=ADAPTER_REPO_ID,
        repo_type="model",
    )
    print(f"Private adapter staged at https://huggingface.co/{ADAPTER_REPO_ID}")
else:
    print("Private adapter publication is disabled.")

# %%
# @title 12. Merge and publish private 16-bit weights (high-RAM runtime recommended)
PUBLISH_PRIVATE_MERGED_MODEL = False  # @param {type:"boolean"}

if PUBLISH_PRIVATE_MERGED_MODEL:
    assert_publishable()
    api = HfApi(token=HF_TOKEN)
    api.create_repo(MERGED_REPO_ID, repo_type="model", private=True, exist_ok=True)
    model.push_to_hub_merged(
        MERGED_REPO_ID,
        processor,
        save_method="merged_16bit",
        token=HF_TOKEN,
    )
    print(f"Private merged model staged at https://huggingface.co/{MERGED_REPO_ID}")
else:
    print("Merged-model publication is disabled.")

# %%
# @title 13. Final public release gate
PUBLIC_RELEASE_CONFIRMATION = ""  # @param {type:"string"}

if PUBLIC_RELEASE_CONFIRMATION:
    assert_publishable()
    if PUBLIC_RELEASE_CONFIRMATION != "PUBLIC_RELEASE":
        raise RuntimeError('Type the exact confirmation "PUBLIC_RELEASE"')
    api = HfApi(token=HF_TOKEN)
    for repo_id in (ADAPTER_REPO_ID, MERGED_REPO_ID):
        api.model_info(repo_id)
        api.update_repo_settings(repo_id=repo_id, private=False)
    print("ECOThinker V1 adapter and merged model are now public.")
else:
    print("Public release gate is closed.")
