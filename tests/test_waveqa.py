from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from waveqa.evaluate import bbox_iou, evaluate_records, numeric_match
from waveqa.models.common import parse_structured_answer
from waveqa.rendering import WaveformChannel, render_diagnostic_bundle, render_multiscale
from waveqa.schema import (
    BenchmarkSample,
    BoundingBox,
    LabelTier,
    MediaItem,
    Modality,
    ParameterTarget,
    PredictionRecord,
    Provenance,
    StructuredAnswer,
    TaskType,
)
from waveqa.split import assert_no_patient_leakage, assign_patient_splits
from waveqa.sft import to_qwen_sft_record


def sample(sample_id: str = "s1", patient_id: str = "p1") -> BenchmarkSample:
    return BenchmarkSample(
        sample_id=sample_id,
        patient_id=patient_id,
        task=TaskType.PARAMETER_EXTRACTION,
        modality=Modality.TREND_PLOT,
        media=[MediaItem(path="image.png", width=10, height=10)],
        prompt="extract",
        answer=StructuredAnswer(parameters=[ParameterTarget(name="HR", value=60, unit="bpm")]),
        provenance=Provenance(
            dataset="fixture",
            source_record="fixture#1",
            label_source="test",
            label_tier=LabelTier.GOLD,
        ),
    )


class SplitTests(unittest.TestCase):
    def test_patient_group_stays_in_one_split(self) -> None:
        rows = assign_patient_splits([sample("a", "patient"), sample("b", "patient")])
        self.assertEqual(rows[0].split, rows[1].split)
        assert_no_patient_leakage(rows)

    def test_detects_patient_leakage(self) -> None:
        rows = [
            sample("a", "patient").model_copy(update={"split": "train"}),
            sample("b", "patient").model_copy(update={"split": "test"}),
        ]
        with self.assertRaises(ValueError):
            assert_no_patient_leakage(rows)


class MetricTests(unittest.TestCase):
    def test_numeric_tolerance(self) -> None:
        self.assertTrue(numeric_match(100, 101.5, abs_tol=1, rel_tol=0.02))
        self.assertFalse(numeric_match(100, 103, abs_tol=1, rel_tol=0.02))

    def test_bbox_iou(self) -> None:
        box = BoundingBox(x1=0.1, y1=0.1, x2=0.5, y2=0.5)
        self.assertEqual(bbox_iou(box, box), 1.0)

    def test_parameter_evaluation(self) -> None:
        ref = sample().model_copy(update={"split": "test"})
        prediction = PredictionRecord(
            sample_id="s1",
            prediction=StructuredAnswer(
                parameters=[ParameterTarget(name="HR", value=60.5, unit="beats/min")]
            ),
        )
        result = evaluate_records([ref], [prediction])
        self.assertEqual(result["parameter_extraction"]["value_accuracy"], 1.0)
        self.assertEqual(result["parameter_extraction"]["unit_accuracy"], 1.0)
        self.assertIsNone(result["waveform_label_micro_f1"])


class ParsingTests(unittest.TestCase):
    def test_fenced_json(self) -> None:
        payload = StructuredAnswer(
            parameters=[ParameterTarget(name="SpO2", value=98, unit="%")]
        ).model_dump(mode="json")
        answer = parse_structured_answer("```json\n" + json.dumps(payload) + "\n```")
        self.assertEqual(answer.parameters[0].value, 98)


class RenderingTests(unittest.TestCase):
    def test_multiscale_rendering(self) -> None:
        values = [float(index % 20) for index in range(1000)]
        channel = WaveformChannel("ABP", values, sample_rate_hz=100, unit="mmHg")
        with tempfile.TemporaryDirectory() as directory:
            short_path, long_path = render_multiscale([channel], Path(directory) / "sample")
            self.assertTrue(short_path.exists())
            self.assertTrue(long_path.exists())
            self.assertGreater(short_path.stat().st_size, 100)

    def test_diagnostic_bundle_includes_numeric_trend(self) -> None:
        waveform = WaveformChannel("ABP", [80.0] * 1000, 100, "mmHg")
        trend = WaveformChannel("MAP", [70.0] * 600, 1, "mmHg")
        with tempfile.TemporaryDirectory() as directory:
            bundle = render_diagnostic_bundle(
                [waveform], Path(directory) / "event", trend_channels=[trend]
            )
            self.assertTrue(bundle.short_waveform.exists())
            self.assertTrue(bundle.context_waveform.exists())
            self.assertIsNotNone(bundle.numeric_trend)
            self.assertTrue(bundle.numeric_trend.exists())


class SftTests(unittest.TestCase):
    def test_media_path_is_portable(self) -> None:
        record = to_qwen_sft_record(sample(), "/data/waveqa")
        image_path = record["messages"][0]["content"][0]["image"]
        self.assertEqual(image_path, "/data/waveqa/image.png")


if __name__ == "__main__":
    unittest.main()
