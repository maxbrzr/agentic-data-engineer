"""validate_series on per-observation time-series files (multimodal skill)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from mcp_server.tools import register_tools


class _Collector:
    def __init__(self):
        self.tools = {}

    def tool(self):
        def register(function):
            self.tools[function.__name__] = function
            return function
        return register


TOOLS = _Collector()
register_tools(TOOLS)
validate_series = TOOLS.tools["validate_series"]


class ValidateSeriesToolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        patcher = mock.patch.dict(os.environ, {"MCP_OUTPUT_ROOT": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _series(self, name, offset, rows=4):
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"time_index": range(rows), "f0": [offset + i * 0.5 for i in range(rows)], "f1": [offset] * rows}
        ).to_csv(path, index=False)
        return name

    def _run(self, fmt="csv"):
        train = [
            {"attempt_id": f"a{i}", "series_file_name": self._series(f"train/series/a{i}.csv", i), "case": i % 2}
            for i in range(3)
        ]
        test = [{"attempt_id": "b0", "series_file_name": self._series("test/series/b0.csv", 10), "case": 0}]
        pd.DataFrame(train).to_csv(self.run_dir / "train.csv", index=False)
        pd.DataFrame(test).to_csv(self.run_dir / "test.csv", index=False)

    def _call(self, **kwargs):
        return validate_series(str(self.run_dir), "time_index", **kwargs)

    def test_valid_series_pass_with_summary(self):
        self._run()
        result = self._call()
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual({"train": 3, "test": 1}, result["files"])
        self.assertEqual({"0": ["time_index", "f0", "f1"]}, result["columns"])
        self.assertEqual({"min": 4, "median": 4, "max": 4}, result["length"])

    def test_list_references_check_each_stream(self):
        self._run()
        for base, manifest in ((100, "train.csv"), (200, "test.csv")):
            frame = pd.read_csv(self.run_dir / manifest)
            frame["series_file_name"] = [
                str([name, self._series(name.replace(".csv", "_tool.csv"), base + i)])
                for i, name in enumerate(frame["series_file_name"])
            ]
            frame.to_csv(self.run_dir / manifest, index=False)
        result = self._call()
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(2, result["streams"])

    def test_unreferenced_file_fails(self):
        self._run()
        self._series("train/series/extra.csv", 50)
        result = self._call()
        self.assertFalse(result["ok"])
        self.assertIn("not referenced", result["problems"][0])

    def test_column_mismatch_fails(self):
        self._run()
        pd.DataFrame({"time_index": [0, 1], "f0": [1.0, 2.0]}).to_csv(
            self.run_dir / "test/series/b0.csv", index=False
        )
        result = self._call()
        self.assertFalse(result["ok"])
        self.assertIn("columns", result["problems"][0])

    def test_time_must_increase(self):
        self._run()
        pd.DataFrame({"time_index": [0, 2, 1, 3], "f0": [1.0] * 4, "f1": [0.0] * 4}).to_csv(
            self.run_dir / "test/series/b0.csv", index=False
        )
        result = self._call()
        self.assertFalse(result["ok"])
        self.assertIn("strictly increasing", result["problems"][0])

    def test_empty_cell_fails(self):
        self._run()
        (self.run_dir / "train/series/a1.csv").write_text("time_index,f0,f1\n0,1.0,\n1,2.0,3\n")
        result = self._call()
        self.assertFalse(result["ok"])
        self.assertIn("empty cells", result["problems"][0])

    def test_non_numeric_channel_needs_exclusion(self):
        self._run()
        (self.run_dir / "train/series/a1.csv").write_text("time_index,f0,f1\n0,1.0,x\n1,2.0,y\n")
        self.assertIn("not numeric", self._call()["problems"][0])

    def test_identical_files_across_splits_fail(self):
        self._run()
        (self.run_dir / "test/series/b0.csv").write_bytes((self.run_dir / "train/series/a0.csv").read_bytes())
        result = self._call()
        self.assertFalse(result["ok"])
        self.assertIn("Byte-identical", result["problems"][0])

    def test_file_shared_by_two_rows_fails(self):
        self._run()
        frame = pd.read_csv(self.run_dir / "train.csv")
        frame.loc[1, "series_file_name"] = frame.loc[0, "series_file_name"]
        frame.to_csv(self.run_dir / "train.csv", index=False)
        (self.run_dir / "train/series/a1.csv").unlink()
        self.assertIn("more than once", self._call()["problems"][0])

    def test_path_outside_series_folder_fails(self):
        self._run()
        frame = pd.read_csv(self.run_dir / "test.csv")
        frame.loc[0, "series_file_name"] = "test/other/b0.csv"
        frame.to_csv(self.run_dir / "test.csv", index=False)
        self.assertIn("test/series/", self._call()["problems"][0])

    def test_format_must_match_manifest(self):
        self._run()
        source = self.run_dir / "test/series/b0.csv"
        pd.read_csv(source).to_parquet(self.run_dir / "test/series/b0.parquet")
        source.unlink()
        frame = pd.read_csv(self.run_dir / "test.csv")
        frame.loc[0, "series_file_name"] = "test/series/b0.parquet"
        frame.to_csv(self.run_dir / "test.csv", index=False)
        self.assertIn("manifest format", self._call()["problems"][0])


if __name__ == "__main__":
    unittest.main()
