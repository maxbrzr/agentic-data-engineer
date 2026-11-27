from pathlib import Path
import contextlib
import io
import unittest
from unittest import mock

from agentic_data_engineer import cli


class FakePipeline:
    """Fails preparation for one example and records what ran."""

    instances = []

    def __init__(self, **kwargs):
        self.prepared = []
        self.runs = []
        FakePipeline.instances.append(self)

    def prepare(self, spec):
        self.prepared.append(spec.key)
        if spec.key == "machine-failure":
            raise ValueError("DCAT metadata is missing values required for Croissant generation: ['license'].")
        return f"retrieved-{spec.key}"

    def run_spec(self, spec, *, prepared):
        self.runs.append((spec.key, prepared))
        return mock.MagicMock()


class CliTests(unittest.TestCase):
    def setUp(self):
        FakePipeline.instances.clear()

    def _main(self, *args):
        sandbox = mock.MagicMock()
        stderr = io.StringIO()
        with (
            mock.patch.object(cli, "DataEngineeringPipeline", FakePipeline),
            mock.patch.object(cli.McpCheckRunner, "available", return_value=True),
            mock.patch.object(cli.McpCheckRunner, "tool_names", return_value=set(cli.ALLOWED_TOOLS)),
            mock.patch.object(cli, "stop_mcp_server"),
            mock.patch(
                "agentic_data_engineer.agent.opencode_sandbox.OpencodeSandboxManager",
                return_value=sandbox,
            ),
            contextlib.redirect_stderr(stderr),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = cli.main(["--harness", "opencode", "--provider", "kit", *args])
        return code, stderr.getvalue(), sandbox

    def test_failed_preflight_is_one_line_and_starts_no_sandbox(self):
        code, stderr, sandbox = self._main("--example", "machine-failure")

        self.assertEqual(1, code)
        self.assertIn("machine-failure: error: DCAT metadata is missing", stderr)
        self.assertNotIn("Traceback", stderr)
        sandbox.ensure.assert_not_called()
        self.assertEqual([], FakePipeline.instances[0].runs)

    def test_a_failing_example_does_not_stop_the_others(self):
        code, stderr, sandbox = self._main(
            "--example", "machine-failure", "--example", "edge-ai-industrial-robot-motion"
        )

        self.assertEqual(1, code)
        self.assertIn("failed: machine-failure", stderr)
        pipeline = FakePipeline.instances[0]
        self.assertEqual(
            [("edge-ai-industrial-robot-motion", "retrieved-edge-ai-industrial-robot-motion")],
            pipeline.runs,
        )
        # The OpenCode harness starts the sandbox per run directory, not the CLI.
        sandbox.ensure.assert_not_called()

    def test_mcp_server_is_started_and_stopped_only_if_needed(self):
        calls = []
        runner = mock.MagicMock(url="http://x/mcp")
        runner.available.side_effect = [False, True]
        started = cli.ensure_mcp_server(Path("/ws"), runner, starter=lambda cmd, **kw: calls.append(cmd))
        self.assertTrue(started)
        self.assertEqual([["/ws/scripts/mcp", "start"]], calls)
        runner.available.side_effect = [True]
        runner.tool_names.return_value = set(cli.ALLOWED_TOOLS)
        self.assertFalse(cli.ensure_mcp_server(Path("/ws"), runner, starter=lambda cmd, **kw: calls.append(cmd)))
        self.assertEqual(1, len(calls))

    def test_running_server_without_current_tools_is_rejected(self):
        runner = mock.MagicMock(url="http://x/mcp")
        runner.available.return_value = True
        runner.tool_names.return_value = set(cli.ALLOWED_TOOLS) - {"validate_series"}
        with self.assertRaisesRegex(RuntimeError, "lacks validate_series.*scripts/mcp stop"):
            cli.ensure_mcp_server(Path("/ws"), runner, starter=lambda cmd, **kw: None)

    def test_positional_datasets_and_urls(self):
        parser = cli.build_parser()
        args = parser.parse_args(["machine-failure", "https://example.org/dataset/x"])
        specs = cli._selected_specs(args, parser)
        self.assertEqual("machine-failure", specs[0].key)
        self.assertTrue(specs[1].key.startswith("url-"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli._selected_specs(parser.parse_args(["no-such-example"]), parser)