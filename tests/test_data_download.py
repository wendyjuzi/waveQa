from __future__ import annotations

import unittest
import gzip
import tempfile
from pathlib import Path
from unittest.mock import patch

from waveqa.datasets.vitaldb_download import (
    CATEGORIES,
    _fetch_csv,
    _matching_cases,
    _normalize_categories,
)


class DataCategoryTests(unittest.TestCase):
    def test_multimodal_core_requires_all_waveforms(self) -> None:
        index = {
            1: {"SNUADC/ECG_II", "SNUADC/ART", "SNUADC/PLETH", "Primus/CO2"},
            2: {"SNUADC/ECG_II", "SNUADC/ART", "SNUADC/PLETH"},
        }
        self.assertEqual(_matching_cases(CATEGORIES["multimodal_core"], index), [1])

    def test_advanced_hemodynamics_accepts_either_device(self) -> None:
        index = {
            1: {"EV1000/CO"},
            2: {"Vigileo/CO"},
            3: {"Solar8000/HR"},
        }
        self.assertEqual(_matching_cases(CATEGORIES["advanced_hemodynamics"], index), [1, 2])

    def test_all_expands_to_every_category(self) -> None:
        self.assertEqual(_normalize_categories(["all"]), sorted(CATEGORIES))

    def test_unknown_category_fails(self) -> None:
        with self.assertRaises(ValueError):
            _normalize_categories(["not-a-category"])

    def test_gzip_csv_index_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "trks.csv"
            target.write_bytes(gzip.compress(b"caseid,tname,tid\n1,SNUADC/ECG_II,abc\n"))
            with patch("waveqa.datasets.vitaldb_download._download_file", return_value="existing"):
                rows = _fetch_csv("https://example.invalid/trks", target, 1)
            self.assertEqual(rows[0]["tname"], "SNUADC/ECG_II")
            self.assertTrue(target.read_bytes().startswith(b"caseid"))


if __name__ == "__main__":
    unittest.main()
