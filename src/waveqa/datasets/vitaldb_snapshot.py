from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from waveqa.schema import (
    BenchmarkSample,
    LabelTier,
    MediaItem,
    Modality,
    ParameterTarget,
    Provenance,
    StructuredAnswer,
    TaskType,
)
from waveqa.split import assign_patient_splits

TIMESTAMP_RE = re.compile(r"relative timestamp:\s*(\d+)\s*sec", re.IGNORECASE)
IMAGE_RE = re.compile(r"case_(?P<caseid>\d+)_T(?P<timestamp>\d+)_a(?P<anchor>\d+)\.png$")

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp(snapshot: dict[str, Any]) -> int:
    match = TIMESTAMP_RE.search(str(snapshot.get("intraop_stage", "")))
    if not match:
        raise ValueError("snapshot has no parseable relative timestamp")
    return int(match.group(1))


def _image_index(image_dir: Path) -> dict[tuple[int, int], list[Path]]:
    index: dict[tuple[int, int], list[Path]] = {}
    for path in image_dir.glob("*.png"):
        match = IMAGE_RE.fullmatch(path.name)
        if not match:
            continue
        key = (int(match.group("caseid")), int(match.group("timestamp")))
        index.setdefault(key, []).append(path)
    for paths in index.values():
        paths.sort(key=lambda p: p.name)
    return index


def _parameter_targets(snapshot: dict[str, Any]) -> list[ParameterTarget]:
    targets: list[ParameterTarget] = []
    for name, stats in snapshot.get("vital_stats", {}).items():
        if not isinstance(stats, dict) or stats.get("end") is None:
            continue
        canonical = str(name).upper().replace("MAP", "MBP")
        targets.append(
            ParameterTarget(
                name=canonical,
                value=round(float(stats["end"]), 3),
            )
        )
    return targets


def iter_vitaldb_samples(
    dataset_root: str | Path,
    compute_hashes: bool = False,
) -> Iterator[BenchmarkSample]:
    root = Path(dataset_root).resolve()
    snapshots_path = root / "datasets" / "snapshots.json"
    image_dir = root / "images"
    rows = json.loads(snapshots_path.read_text(encoding="utf-8"))
    index = _image_index(image_dir)

    for row_no, row in enumerate(rows):
        caseid = int(row["caseid"])
        snapshot = row["snapshot"]
        timestamp = _timestamp(snapshot)
        matches = index.get((caseid, timestamp), [])
        if len(matches) != 1:
            continue
        image_path = matches[0]
        with Image.open(image_path) as image:
            width, height = image.size
        clinical = snapshot.get("clinical_table_all_fields", {})
        patient_id = str(clinical.get("subjectid") or f"case-{caseid}")
        targets = _parameter_targets(snapshot)
        if not targets:
            continue
        yield BenchmarkSample(
            sample_id=f"vitaldb-{caseid}-{timestamp}-parameters",
            patient_id=patient_id,
            study_id=f"case-{caseid}",
            task=TaskType.PARAMETER_EXTRACTION,
            modality=Modality.TREND_PLOT,
            media=[
                MediaItem(
                    path=image_path.relative_to(root.parent).as_posix(),
                    sha256=_sha256(image_path) if compute_hashes else None,
                    width=width,
                    height=height,
                )
            ],
            prompt=(
                "Read the latest value at the right edge of every visible physiologic trend. "
                "Return JSON only, using the requested schema. Do not infer absent channels, "
                "alarm thresholds, raw-waveform morphology, or clinical treatment."
            ),
            answer=StructuredAnswer(parameters=targets),
            provenance=Provenance(
                dataset="VitalDB-derived perioperative trend snapshots",
                source_record=f"datasets/snapshots.json#{row_no}",
                label_source="structured VitalDB values used to render the trend plot",
                label_tier=LabelTier.SILVER,
                license="CC BY-NC-SA 4.0 (verify against the source release before redistribution)",
                notes=[
                    "Automatically aligned silver label; not clinician-verified.",
                    "Image is a rendered low-frequency trend plot, not a raw morphology waveform.",
                    "Units are excluded because unit text is not visibly rendered in these plots.",
                    "Alarm metadata is intentionally excluded because no device alarm is visible.",
                ],
            ),
            metadata={
                "caseid": caseid,
                "timestamp_sec": timestamp,
                "surgery_group": row.get("surgery_group"),
                "sample_category": snapshot.get("sample_category"),
                "source_waveform_image_path": snapshot.get("waveform_image_path"),
            },
        )


def build_vitaldb_manifest(
    dataset_root: str | Path,
    compute_hashes: bool = False,
    salt: str = "waveqa-v1",
) -> list[BenchmarkSample]:
    samples = list(iter_vitaldb_samples(dataset_root, compute_hashes=compute_hashes))
    return assign_patient_splits(samples, salt=salt)


def audit_vitaldb(dataset_root: str | Path) -> dict[str, Any]:
    root = Path(dataset_root).resolve()
    snapshots_path = root / "datasets" / "snapshots.json"
    generated_path = root / "datasets" / "gpt_vitaldb_miller_all.jsonl"
    image_dir = root / "images"

    rows = json.loads(snapshots_path.read_text(encoding="utf-8"))
    images = sorted(image_dir.glob("*.png"))
    image_keys: Counter[tuple[int, int]] = Counter()
    dimensions: Counter[str] = Counter()
    image_cases: set[int] = set()
    for path in images:
        match = IMAGE_RE.fullmatch(path.name)
        if match:
            caseid = int(match.group("caseid"))
            timestamp = int(match.group("timestamp"))
            image_keys[(caseid, timestamp)] += 1
            image_cases.add(caseid)
        with Image.open(path) as image:
            dimensions[f"{image.width}x{image.height}"] += 1

    snapshot_keys: Counter[tuple[int, int]] = Counter()
    subject_ids: set[str] = set()
    available_tracks: Counter[str] = Counter()
    for row in rows:
        snapshot = row.get("snapshot", {})
        try:
            snapshot_keys[(int(row["caseid"]), _timestamp(snapshot))] += 1
        except ValueError:
            pass
        clinical = snapshot.get("clinical_table_all_fields", {})
        if clinical.get("subjectid") is not None:
            subject_ids.add(str(clinical["subjectid"]))
        for name, stats in snapshot.get("vital_stats", {}).items():
            if isinstance(stats, dict) and stats.get("end") is not None:
                available_tracks[str(name).upper()] += 1

    generated_rows = 0
    generated_cases: set[int] = set()
    mojibake_rows = 0
    if generated_path.exists():
        with generated_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                generated_rows += 1
                record = json.loads(line)
                generated_cases.add(int(record["caseid"]))
                text = str(record.get("llm_output", ""))
                if any(token in text for token in ("銆", "锛", "鏄", "鈥")):
                    mojibake_rows += 1

    matched_unique = sum(1 for key, count in snapshot_keys.items() if count == 1 and image_keys[key] == 1)
    manifest = build_vitaldb_manifest(root)
    split_counts = Counter(sample.split for sample in manifest)
    split_patients: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for sample in manifest:
        split_patients[sample.split].add(sample.patient_id)  # type: ignore[index]

    return {
        "dataset_root": str(root),
        "snapshots": len(rows),
        "snapshot_cases": len({int(row["caseid"]) for row in rows}),
        "subjects": len(subject_ids),
        "images": len(images),
        "image_cases": len(image_cases),
        "image_dimensions": dict(sorted(dimensions.items())),
        "generated_llm_rows": generated_rows,
        "generated_llm_cases": len(generated_cases),
        "generated_llm_rows_with_mojibake_signal": mojibake_rows,
        "unique_snapshot_image_matches": matched_unique,
        "manifest_samples": len(manifest),
        "unmatched_or_ambiguous_snapshots": len(rows) - matched_unique,
        "orphan_or_ambiguous_images": len(images) - matched_unique,
        "available_parameter_targets": dict(sorted(available_tracks.items())),
        "split_samples": dict(split_counts),
        "split_patients": {key: len(value) for key, value in split_patients.items()},
        "supported_now": ["trend-plot latest-value extraction"],
        "not_supported_by_current_assets": [
            "raw ECG/ABP/Pleth/EtCO2 morphology understanding",
            "bedside-monitor OCR, alarm thresholds, and device-state extraction",
            "monitor-screen grounding",
            "TEE anatomy or lesion grounding and description",
            "chest-radiograph description",
            "12-lead diagnostic ECG description",
        ],
        "critical_warnings": [
            "Do not use GPT/Miller-generated clinical recommendations as benchmark ground truth.",
            "Keep every subject in exactly one split; case-level random splitting can leak patients.",
            "Silver targets are derived from the same structured values used to render the images.",
            "The current trend plots are not a proxy for high-frequency waveform morphology.",
        ],
    }
