from __future__ import annotations

import hashlib
from collections.abc import Iterable

from waveqa.schema import BenchmarkSample


def split_for_group(
    group_id: str,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.1,
    salt: str = "waveqa-v1",
) -> str:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("validation_fraction produces an invalid split")
    digest = hashlib.sha256(f"{salt}:{group_id}".encode("utf-8")).digest()
    score = int.from_bytes(digest[:8], "big") / 2**64
    if score < train_fraction:
        return "train"
    if score < train_fraction + validation_fraction:
        return "validation"
    return "test"


def assign_patient_splits(
    samples: Iterable[BenchmarkSample],
    train_fraction: float = 0.7,
    validation_fraction: float = 0.1,
    salt: str = "waveqa-v1",
) -> list[BenchmarkSample]:
    assigned: list[BenchmarkSample] = []
    patient_to_split: dict[str, str] = {}
    for sample in samples:
        split = patient_to_split.setdefault(
            sample.patient_id,
            split_for_group(sample.patient_id, train_fraction, validation_fraction, salt),
        )
        assigned.append(sample.model_copy(update={"split": split}))
    return assigned


def assert_no_patient_leakage(samples: Iterable[BenchmarkSample]) -> None:
    seen: dict[str, str] = {}
    for sample in samples:
        if sample.split is None:
            raise ValueError(f"sample {sample.sample_id} has no split")
        previous = seen.setdefault(sample.patient_id, sample.split)
        if previous != sample.split:
            raise ValueError(
                f"patient {sample.patient_id} appears in both {previous} and {sample.split}"
            )
