"""run_host_checks: required validator calls derived from the plan and the manifests."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_data_engineer.host_checks import run_host_checks


class _OkRunner:
    name = "ok"

    def __init__(self):
        self.tools = []

    def call(self, tool, arguments):
        self.tools.append(tool)
        return {"ok": True, "problems": []}


def _plan(checks):
    return {"modality": "multimodal", "checks": checks}


IMAGE = {"tool": "validate_image", "arguments": {"target_col": "case"}}
SERIES = {"tool": "validate_series", "arguments": {"time_col": "time_index"}}


class SeriesRequirementTests(unittest.TestCase):
    def _run(self, plan, columns, fmt="csv"):
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            frame = pd.DataFrame([[0] * len(columns)], columns=columns)
            if fmt == "csv":
                frame.to_csv(out / "train.csv", index=False)
            else:
                frame.to_parquet(out / "train.parquet")
            (out / "validation.json").write_text(json.dumps(plan), encoding="utf-8")
            runner = _OkRunner()
            problems, _ = run_host_checks(runner, out, augmentation=False)
            return problems, runner.tools

    def test_series_column_requires_validate_series(self):
        problems, _ = self._run(_plan([IMAGE]), ["image_file_name", "series_file_name", "case"])
        self.assertIn("validation.json does not declare the required validate_series call.", problems)

    def test_parquet_manifest_is_read_too(self):
        problems, _ = self._run(_plan([IMAGE]), ["image_file_name", "series_file_name", "case"], fmt="parquet")
        self.assertTrue(any("validate_series" in problem for problem in problems))

    def test_declared_validate_series_is_replayed(self):
        problems, tools = self._run(_plan([IMAGE, SERIES]), ["image_file_name", "series_file_name", "case"])
        self.assertEqual([], problems)
        self.assertIn("validate_series", tools)

    def test_no_series_column_no_requirement(self):
        problems, _ = self._run(_plan([IMAGE]), ["image_file_name", "case"])
        self.assertEqual([], problems)


if __name__ == "__main__":
    unittest.main()
