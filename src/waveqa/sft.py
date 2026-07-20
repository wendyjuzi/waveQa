from __future__ import annotations

import json
from pathlib import Path

from waveqa.models.common import answer_schema_instruction, knowledge_context_instruction
from waveqa.schema import BenchmarkSample, TaskType


def to_qwen_sft_record(sample: BenchmarkSample, media_root: str | Path = ".") -> dict:
    if sample.task == TaskType.ANESTHESIA_DIAGNOSIS and sample.answer.diagnosis is None:
        raise ValueError("unlabeled anesthesia candidates cannot be exported as SFT targets")
    root = Path(media_root)
    user_content = [
        {"type": "image", "image": (root / item.path).as_posix()}
        for item in sample.media
        if item.media_type == "image"
    ]
    user_content.append(
        {
            "type": "text",
            "text": sample.prompt
            + knowledge_context_instruction(sample.knowledge_references)
            + answer_schema_instruction(sample.task),
        }
    )
    answer = json.dumps(sample.answer.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
    return {
        "id": sample.sample_id,
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
        "metadata": {
            "patient_id": sample.patient_id,
            "task": sample.task.value,
            "modality": sample.modality.value,
            "label_tier": sample.provenance.label_tier.value,
            "split": sample.split,
        },
    }
