"""LoRA SFT entry point for WaveQA Qwen2.5-VL exports.

Run this only on a CUDA server. The test split must never be passed here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-vision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attn-implementation", default="sdpa")
    return parser.parse_args()


class JsonlDataset:
    def __init__(self, path: str) -> None:
        self.rows = []
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("metadata", {}).get("split") == "test":
                    raise ValueError(f"test data found in training input at line {line_no}")
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def main() -> None:
    args = parse_args()
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit("Install the training dependencies with: pip install -e .[hf]") from exc

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    processor.tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
    )
    if args.freeze_vision:
        for name, parameter in model.named_parameters():
            if "visual" in name:
                parameter.requires_grad = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )

    def collate(batch: list[dict]) -> dict:
        full_messages = [row["messages"] for row in batch]
        prompt_messages = [[message for message in row["messages"] if message["role"] != "assistant"] for row in batch]
        full_texts = [
            processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            for messages in full_messages
        ]
        image_inputs, video_inputs = [], []
        for messages in full_messages:
            images, videos = process_vision_info(messages)
            image_inputs.extend(images or [])
            video_inputs.extend(videos or [])
        encoded = processor(
            text=full_texts,
            images=image_inputs or None,
            videos=video_inputs or None,
            padding=True,
            return_tensors="pt",
        )
        labels = encoded["input_ids"].clone()
        for index, messages in enumerate(prompt_messages):
            prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            prompt_encoded = processor(
                text=[prompt_text],
                images=images,
                videos=videos,
                padding=False,
                return_tensors="pt",
            )
            prompt_length = prompt_encoded["input_ids"].shape[1]
            labels[index, :prompt_length] = -100
        labels[encoded["attention_mask"] == 0] = -100
        encoded["labels"] = labels
        return encoded

    train_dataset = JsonlDataset(args.train_jsonl)
    eval_dataset = JsonlDataset(args.validation_jsonl) if args.validation_jsonl else None
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=200 if eval_dataset else None,
        bf16=args.bf16,
        fp16=not args.bf16,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
