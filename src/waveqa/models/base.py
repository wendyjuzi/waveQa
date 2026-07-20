from __future__ import annotations

from abc import ABC, abstractmethod

from waveqa.schema import BenchmarkSample, PredictionRecord


class VisionLanguageBackend(ABC):
    @abstractmethod
    def predict(self, sample: BenchmarkSample) -> PredictionRecord:
        """Run one sample and return both parsed and raw output."""

