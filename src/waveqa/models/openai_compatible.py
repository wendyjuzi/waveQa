from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from waveqa.models.base import VisionLanguageBackend
from waveqa.models.common import (
    answer_schema_instruction,
    knowledge_context_instruction,
    parse_structured_answer,
)
from waveqa.schema import BenchmarkSample, PredictionRecord


class OpenAICompatibleBackend(VisionLanguageBackend):
    """Dependency-free client for vLLM and other OpenAI-compatible VLM servers."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        media_root: str | Path = ".",
        timeout_sec: float = 120,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv("WAVEQA_API_KEY") or "EMPTY"
        self.media_root = Path(media_root)
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _image_url(self, relative_path: str) -> str:
        path = (self.media_root / relative_path).resolve()
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def predict(self, sample: BenchmarkSample) -> PredictionRecord:
        content: list[dict] = []
        for item in sample.media:
            if item.media_type != "image":
                return PredictionRecord(
                    sample_id=sample.sample_id,
                    error="OpenAICompatibleBackend currently accepts images only",
                    model=self.model,
                )
            content.append({"type": "image_url", "image_url": {"url": self._image_url(item.path)}})
        content.append(
            {
                "type": "text",
                "text": sample.prompt
                + knowledge_context_instruction(sample.knowledge_references)
                + answer_schema_instruction(sample.task),
            }
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                result = json.loads(response.read().decode("utf-8"))
            raw = result["choices"][0]["message"]["content"]
            parsed = parse_structured_answer(raw)
            return PredictionRecord(
                sample_id=sample.sample_id,
                prediction=parsed,
                raw_output=raw,
                model=self.model,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError) as exc:
            return PredictionRecord(
                sample_id=sample.sample_id,
                error=str(exc),
                model=self.model,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
