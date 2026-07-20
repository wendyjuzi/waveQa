from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from waveqa.annotation import promote_auto_annotations
from waveqa.datasets import build_anesthesia_diagnosis_sample
from waveqa.evaluate import evaluate_records
from waveqa.models.common import answer_schema_instruction, knowledge_context_instruction
from waveqa.rendering import WaveformChannel
from waveqa.schema import (
    BenchmarkSample,
    KnowledgeDocumentType,
    KnowledgeReference,
    LabelTier,
    PredictionRecord,
)
from waveqa.sft import to_qwen_sft_record


ROOT = Path(__file__).resolve().parents[1]


def diagnosis_sample() -> BenchmarkSample:
    payload = json.loads(
        (ROOT / "configs" / "anesthesia_diagnosis.example.json").read_text(encoding="utf-8")
    )
    return BenchmarkSample.model_validate(payload)


class AnesthesiaDiagnosisSchemaTests(unittest.TestCase):
    def test_example_is_valid(self) -> None:
        sample = diagnosis_sample()
        self.assertEqual(sample.answer.diagnosis.primary_diagnosis, "intraoperative_hypotension")
        self.assertEqual(sample.media[0].visible_until_sec, 0.0)
        self.assertEqual(sample.provenance.label_tier, LabelTier.WEAK)

    def test_future_evidence_is_rejected(self) -> None:
        payload = diagnosis_sample().model_dump(mode="json")
        payload["answer"]["diagnosis"]["evidence"][0]["temporal_end_sec"] = 1.0
        with self.assertRaises(ValidationError):
            BenchmarkSample.model_validate(payload)

    def test_future_image_is_rejected(self) -> None:
        payload = diagnosis_sample().model_dump(mode="json")
        payload["media"][0]["visible_until_sec"] = 1.0
        with self.assertRaises(ValidationError):
            BenchmarkSample.model_validate(payload)

    def test_diagnosis_task_requires_diagnosis(self) -> None:
        payload = diagnosis_sample().model_dump(mode="json")
        payload["answer"]["diagnosis"] = None
        with self.assertRaises(ValidationError):
            BenchmarkSample.model_validate(payload)

    def test_post_t0_audit_is_not_in_qwen_target(self) -> None:
        record = to_qwen_sft_record(diagnosis_sample())
        target = json.loads(record["messages"][1]["content"][0]["text"])
        self.assertNotIn("outcome_audit", target)
        self.assertNotIn("actual_interventions", target["diagnosis"])

    def test_diagnosis_prompt_has_diagnosis_contract(self) -> None:
        prompt = answer_schema_instruction("anesthesia_diagnosis")
        self.assertIn('"diagnosis"', prompt)
        self.assertIn("Do not infer or report any intervention or outcome after T0", prompt)

    def test_builder_pairs_images_with_supplied_diagnosis(self) -> None:
        reference = diagnosis_sample()
        waveform = WaveformChannel("ABP", [80.0] * 1000, 100, "mmHg")
        trend = WaveformChannel("MAP", [60.0] * 600, 1, "mmHg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            built = build_anesthesia_diagnosis_sample(
                sample_id="event-built",
                patient_id="patient-built",
                study_id="case-built",
                diagnosis=reference.answer.diagnosis,
                provenance=reference.provenance,
                waveform_channels=[waveform],
                trend_channels=[trend],
                output_prefix=root / "images" / "event-built",
                media_root=root,
            )
            self.assertEqual(len(built.media), 3)
            self.assertEqual(built.answer.diagnosis, reference.answer.diagnosis)
            self.assertTrue((root / built.media[0].path).exists())

    def test_unlabeled_candidate_can_be_auto_promoted(self) -> None:
        reference = diagnosis_sample()
        knowledge = KnowledgeReference(
            reference_id="manual-1",
            document_type=KnowledgeDocumentType.DEVICE_MANUAL,
            title="Device manual",
            section="ABP signal quality",
            excerpt="Check damping and transducer zero before interpretation.",
        )
        waveform = WaveformChannel("ABP", [80.0] * 1000, 100, "mmHg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = build_anesthesia_diagnosis_sample(
                sample_id="candidate-1",
                patient_id="patient-1",
                study_id="case-1",
                diagnosis=None,
                provenance=reference.provenance,
                waveform_channels=[waveform],
                knowledge_references=[knowledge],
                output_prefix=root / "images" / "candidate-1",
                media_root=root,
            )
            self.assertIsNone(candidate.answer.diagnosis)
            prediction = PredictionRecord(
                sample_id=candidate.sample_id,
                prediction=reference.answer,
                model="Qwen-VL-teacher",
            )
            promoted, stats = promote_auto_annotations(
                [candidate], [prediction], prompt_version="prompt-v1"
            )
            self.assertEqual(stats["promoted"], 1)
            self.assertEqual(promoted[0].provenance.label_tier, LabelTier.WEAK)
            self.assertEqual(promoted[0].provenance.annotation_model, "Qwen-VL-teacher")
            self.assertEqual(promoted[0].provenance.knowledge_reference_ids, ["manual-1"])

    def test_knowledge_excerpt_is_added_to_prompt(self) -> None:
        reference = diagnosis_sample().knowledge_references[0]
        context = knowledge_context_instruction([reference])
        self.assertIn(reference.reference_id, context)
        self.assertIn(reference.excerpt, context)


class AnesthesiaDiagnosisMetricTests(unittest.TestCase):
    def test_exact_diagnosis_scores_one(self) -> None:
        sample = diagnosis_sample()
        prediction = PredictionRecord(sample_id=sample.sample_id, prediction=sample.answer)
        metrics = evaluate_records([sample], [prediction])["anesthesia_diagnosis"]
        self.assertEqual(metrics["primary_diagnosis_accuracy"], 1.0)
        self.assertEqual(metrics["diagnostic_family_accuracy"], 1.0)
        self.assertEqual(metrics["observable_finding_micro_f1"], 1.0)
        self.assertEqual(metrics["recommended_action_micro_f1"], 1.0)

    def test_missing_prediction_is_penalized(self) -> None:
        metrics = evaluate_records([diagnosis_sample()], [])["anesthesia_diagnosis"]
        self.assertEqual(metrics["primary_diagnosis_accuracy"], 0.0)
        self.assertEqual(metrics["status_accuracy"], 0.0)
        self.assertEqual(metrics["observable_finding_micro_f1"], 0.0)
        self.assertEqual(metrics["recommended_action_micro_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
