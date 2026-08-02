#!/usr/bin/env python
"""Interactive local chat for Qwen3.5-4B with an optional ECOThinker adapter."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3.5-4B")
    parser.add_argument(
        "--adapter",
        help="Local adapter directory or Hugging Face adapter id (optional)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--history-turns", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    print(f"Model yükleniyor: {args.base}")
    print(f"Aygıt: {device}")
    if not use_cuda:
        print("Uyarı: NVIDIA GPU bulunmadı; CPU yanıtları birkaç dakika sürebilir.")

    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.base,
        torch_dtype="auto",
        device_map=device,
        low_cpu_mem_usage=True,
    )

    if args.adapter:
        from peft import PeftModel

        print(f"ECOThinker adapter yükleniyor: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)

    model.eval()
    history: list[dict] = []
    print("\nSohbet hazır. Çıkmak için /çık, geçmişi silmek için /temizle yazın.")

    while True:
        try:
            prompt = input("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGörüşürüz.")
            break

        if not prompt:
            continue
        if prompt.casefold() in {"/çık", "/cik", "/exit", "/quit"}:
            print("Görüşürüz.")
            break
        if prompt.casefold() in {"/temizle", "/clear"}:
            history.clear()
            print("Konuşma geçmişi temizlendi.")
            continue

        history.append(
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        )
        bounded_history = history[-(args.history_turns * 2 + 1) :]
        inputs = processor.apply_chat_template(
            bounded_history,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        generated = output[0][inputs["input_ids"].shape[-1] :]
        answer = processor.decode(generated, skip_special_tokens=True).strip()
        print(f"\nModel: {answer}")
        history.append(
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        )


if __name__ == "__main__":
    main()
