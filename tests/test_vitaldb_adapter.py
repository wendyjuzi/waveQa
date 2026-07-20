from __future__ import annotations

import unittest
from pathlib import Path

from waveqa.datasets.vitaldb_snapshot import build_vitaldb_manifest
from waveqa.split import assert_no_patient_leakage


class VitalDBAdapterIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(Path("Anes_Dataset/datasets/snapshots.json").exists(), "dataset not present")
    def test_builds_complete_manifest(self) -> None:
        samples = build_vitaldb_manifest("Anes_Dataset")
        self.assertEqual(len(samples), 1667)
        self.assertTrue(all(sample.answer.parameters for sample in samples))
        self.assertTrue(all(not parameter.status for sample in samples for parameter in sample.answer.parameters))
        self.assertTrue(all(not parameter.unit for sample in samples for parameter in sample.answer.parameters))
        assert_no_patient_leakage(samples)


if __name__ == "__main__":
    unittest.main()
