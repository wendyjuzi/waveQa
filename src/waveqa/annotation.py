from __future__ import annotations

from typing import Iterable

from waveqa.schema import BenchmarkSample, LabelTier, PredictionRecord


DIAGNOSIS_FIELDS = (
    "diagnostic_family",
    "primary_diagnosis",
    "status",
    "severity",
    "certainty",
    "secondary_diagnoses",
    "observable_findings",
    "evidence",
    "differential_diagnoses",
    "likely_causes",
    "artifacts",
    "urgency",
    "recommended_actions",
    "limitations",
)


def promote_auto_annotations(
    samples: Iterable[BenchmarkSample],
    predictions: Iterable[PredictionRecord],
    *,
    prompt_version: str,
) -> tuple[list[BenchmarkSample], dict[str, int]]:
    """Convert Qwen predictions into explicitly weak benchmark labels."""

    prediction_index = {item.sample_id: item for item in predictions}
    promoted: list[BenchmarkSample] = []
    stats = {"input": 0, "promoted": 0, "missing": 0, "invalid": 0}
    for sample in samples:
        stats["input"] += 1
        record = prediction_index.get(sample.sample_id)
        if record is None:
            stats["missing"] += 1
            continue
        if record.error or record.prediction is None or record.prediction.diagnosis is None:
            stats["invalid"] += 1
            continue
        provenance = sample.provenance.model_copy(
            update={
                "label_source": "Qwen-VL auto-annotation with guideline/manual retrieval",
                "label_tier": LabelTier.WEAK,
                "field_label_tiers": {field: LabelTier.WEAK for field in DIAGNOSIS_FIELDS},
                "reviewed_by": [],
                "annotation_model": record.model,
                "annotation_prompt_version": prompt_version,
                "knowledge_reference_ids": [
                    item.reference_id for item in sample.knowledge_references
                ],
            }
        )
        metadata = dict(sample.metadata)
        metadata["annotation_status"] = "auto_labeled"
        promoted.append(
            sample.model_copy(
                update={
                    "answer": record.prediction,
                    "provenance": provenance,
                    "metadata": metadata,
                }
            )
        )
        stats["promoted"] += 1
    return promoted, stats
