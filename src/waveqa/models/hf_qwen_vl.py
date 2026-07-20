from __future__ import annotations

import time
from pathlib import Path

from waveqa.models.base import VisionLanguageBackend
from waveqa.models.common import (
    answer_schema_instruction,
    knowledge_context_instruction,
    parse_structured_answer,
)
from waveqa.schema import BenchmarkSample, PredictionRecord


class HFQwenVLBackend(VisionLanguageBackend):
    """Lazy local backend for Qwen2.5-VL-compatible Hugging Face checkpoints."""

    def __init__(
        self,
        model_name_or_path: str,
        media_root: str | Path = ".",
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 1024,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
    ) -> None:
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("install the 'hf' extra: pip install -e .[hf]") from exc
        self._torch = __import__("torch")
        self.model_name = model_name_or_path
        self.media_root = Path(media_root)
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            device_map=device_map,
            torch_dtype=torch_dtype,
        ).eval()

    def predict(self, sample: BenchmarkSample) -> PredictionRecord:
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            return PredictionRecord(sample_id=sample.sample_id, error=str(exc), model=self.model_name)
        content: list[dict] = [
            {"type": "image", "image": str((self.media_root / item.path).resolve())}
            for item in sample.media
            if item.media_type == "image"
        ]
        content.append(
            {
                "type": "text",
                "text": sample.prompt
                + knowledge_context_instruction(sample.knowledge_references)
                + answer_schema_instruction(sample.task),
            }
        )
        messages = [{"role": "user", "content": content}]
        started = time.perf_counter()
        try:
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with self._torch.inference_mode():
                output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, output_ids)]
            raw = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            return PredictionRecord(
                sample_id=sample.sample_id,
                prediction=parse_structured_answer(raw),
                raw_output=raw,
                model=self.model_name,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return PredictionRecord(
                sample_id=sample.sample_id,
                error=str(exc),
                model=self.model_name,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
