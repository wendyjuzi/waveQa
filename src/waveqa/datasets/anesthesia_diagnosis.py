from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

from waveqa.rendering import WaveformChannel, render_diagnostic_bundle
from waveqa.schema import (
    AnesthesiaDiagnosisTarget,
    BenchmarkSample,
    ClinicalOutcomeAudit,
    KnowledgeReference,
    MediaItem,
    MediaRole,
    Modality,
    Provenance,
    StructuredAnswer,
    TaskType,
)


DEFAULT_DIAGNOSIS_PROMPT = (
    "Review all synchronized perioperative images up to T0 and return the structured "
    "anesthesia diagnosis. Report only findings supported by visible evidence."
)


def _portable_path(path: Path, media_root: Path) -> str:
    try:
        return path.resolve().relative_to(media_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("rendered images must be located inside media_root") from exc


def build_anesthesia_diagnosis_sample(
    *,
    sample_id: str,
    patient_id: str,
    study_id: str,
    diagnosis: AnesthesiaDiagnosisTarget | None,
    provenance: Provenance,
    waveform_channels: Sequence[WaveformChannel],
    output_prefix: str | Path,
    media_root: str | Path,
    trend_channels: Sequence[WaveformChannel] = (),
    knowledge_references: Sequence[KnowledgeReference] = (),
    outcome_audit: ClinicalOutcomeAudit | None = None,
    index_time_sec: float | None = None,
    prompt: str = DEFAULT_DIAGNOSIS_PROMPT,
    split: Literal["train", "validation", "test"] | None = None,
    short_window_sec: float = 10.0,
    context_window_sec: float = 60.0,
    trend_window_sec: float = 600.0,
    theme: str = "light",
) -> BenchmarkSample:
    """Render images and bind either a supplied label or an unlabeled annotation candidate.

    This function deliberately does not derive diagnosis fields from the signal. Pass
    diagnosis=None to create a candidate for guideline/manual-assisted Qwen annotation.
    """

    root = Path(media_root)
    bundle = render_diagnostic_bundle(
        waveform_channels,
        output_prefix,
        trend_channels=trend_channels,
        short_window_sec=short_window_sec,
        context_window_sec=context_window_sec,
        trend_window_sec=trend_window_sec,
        theme=theme,
    )
    media = [
        MediaItem(
            path=_portable_path(bundle.short_waveform, root),
            role=MediaRole.SHORT_WAVEFORM,
            visible_until_sec=0.0,
        ),
        MediaItem(
            path=_portable_path(bundle.context_waveform, root),
            role=MediaRole.CONTEXT_WAVEFORM,
            visible_until_sec=0.0,
        ),
    ]
    if bundle.numeric_trend is not None:
        media.append(
            MediaItem(
                path=_portable_path(bundle.numeric_trend, root),
                role=MediaRole.NUMERIC_TREND,
                visible_until_sec=0.0,
            )
        )
    metadata = {"time_reference": "all visible times are relative to T0=0"}
    metadata["annotation_status"] = "unlabeled" if diagnosis is None else "labeled"
    if index_time_sec is not None:
        metadata["index_time_sec"] = index_time_sec
    return BenchmarkSample(
        sample_id=sample_id,
        patient_id=patient_id,
        study_id=study_id,
        task=TaskType.ANESTHESIA_DIAGNOSIS,
        modality=Modality.ANESTHESIA_EVENT_PANEL,
        media=media,
        knowledge_references=list(knowledge_references),
        prompt=prompt,
        answer=StructuredAnswer(diagnosis=diagnosis),
        provenance=provenance,
        outcome_audit=outcome_audit,
        split=split,
        metadata=metadata,
    )
