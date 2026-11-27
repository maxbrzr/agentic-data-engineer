"""run_host_checks: validator calls taken from the session, requirements from the manifest."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_data_engineer.host_checks import (
    normalize_tool_name,
    required_tools,
    run_host_checks,
    validator_calls,
)


class _Runner:
    name = "fake"

    def __init__(self):
        self.calls = []

    def call(self, tool, arguments):
        self.calls.append((tool, dict(arguments)))
        return {"ok": True, "problems": []}


def _pi(tool, **arguments):
    return {"tool": f"mcp__ade_tools__{tool}", "arguments": {"run_dir": "/workspace/x", **arguments}}


def _opencode(tool, **arguments):
    return {"tool": f"ade-tools_{tool}", "arguments": {"run_dir": "/workspace/x", **arguments}}


class ValidatorCallTests(unittest.TestCase):
    def test_prefixes_are_removed(self):
        self.assertEqual("validate_image", normalize_tool_name("mcp__ade_tools__validate_image"))
        self.assertEqual("validate_image", normalize_tool_name("ade-tools_validate_image"))
        self.assertEqual("bash", normalize_tool_name("bash"))

    def test_last_call_per_tool_wins_and_run_dir_is_dropped(self):
        calls = validator_calls([
            {"tool": "bash", "arguments": {"command": "ls"}},
            _pi("validate_tabular", target_col="wrong"),
            _pi("validate_image", target_col="case"),
            _pi("check_split_manifests"),
            _pi("validate_tabular", target_col="case"),
        ])
        self.assertEqual(
            [
                {"tool": "validate_tabular", "arguments": {"target_col": "case"}},
                {"tool": "validate_image", "arguments": {"target_col": "case"}},
            ],
            calls,
        )

    def test_different_file_columns_are_kept_apart(self):
        calls = validator_calls([
            _opencode("validate_image", file_column="image_file_name"),
            _opencode("validate_image", file_column="mask_file_name"),
        ])
        self.assertEqual(2, len(calls))


class RequiredToolTests(unittest.TestCase):
    def test_file_columns_decide(self):
        self.assertEqual(
            ["validate_image", "validate_series"],
            required_tools(["image_file_name", "series_file_name", "case"], augmentation=False),
        )

    def test_plain_table_needs_tabular(self):
        self.assertEqual(["validate_tabular"], required_tools(["a", "target"], augmentation=False))

    def test_augmentation(self):
        self.assertEqual(
            ["validate_audio", "validate_augmentation"],
            required_tools(["audio_file_name"], augmentation=True),
        )

    def test_documents_need_no_validator(self):
        self.assertEqual([], required_tools(["document_file_name", "label"], augmentation=False))


class RunHostChecksTests(unittest.TestCase):
    def _run(self, columns, tool_calls, fmt="csv"):
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            frame = pd.DataFrame([[0] * len(columns)], columns=columns)
            if fmt == "csv":
                frame.to_csv(out / "train.csv", index=False)
            else:
                frame.to_parquet(out / "train.parquet")
            runner = _Runner()
            problems, records = run_host_checks(
                runner, out, augmentation=False, tool_calls=tool_calls, tool_run_dir="/workspace/run"
            )
            return problems, runner.calls, records

    COLUMNS = ["image_file_name", "series_file_name", "case"]

    def test_missing_required_validator_is_reported(self):
        problems, _, _ = self._run(self.COLUMNS, [_pi("validate_image")])
        self.assertEqual(1, len(problems))
        self.assertIn("never called validate_series", problems[0])

    def test_parquet_manifest_is_read_too(self):
        problems, _, _ = self._run(self.COLUMNS, [_pi("validate_image")], fmt="parquet")
        self.assertIn("validate_series", problems[0])

    def test_calls_are_replayed_with_host_run_dir(self):
        problems, calls, records = self._run(
            self.COLUMNS,
            [_pi("validate_image", target_col="case"), _pi("validate_series", time_col="t")],
        )
        self.assertEqual([], problems)
        self.assertEqual(
            [
                ("check_split_manifests", {"run_dir": "/workspace/run"}),
                ("validate_image", {"target_col": "case", "run_dir": "/workspace/run"}),
                ("validate_series", {"time_col": "t", "run_dir": "/workspace/run"}),
            ],
            calls,
        )
        self.assertEqual({"time_col": "t"}, records[2]["arguments"])

    def test_no_calls_on_a_plain_table(self):
        problems, _, _ = self._run(["a", "target"], [])
        self.assertIn("never called validate_tabular", problems[0])


if __name__ == "__main__":
    unittest.main()
