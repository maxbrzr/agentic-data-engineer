"""Harnesses report the session's tool calls; Pi removes its session files at close."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic_data_engineer.agent.opencode_logging import save_session_messages
from agentic_data_engineer.agent.pi import PiHarness, PiSettings
from agentic_data_engineer.agent.pi_transcript import pi_tool_calls
from agentic_data_engineer.contracts import AGENT_TRANSCRIPT_NAME


def _pi_session(session_dir: Path) -> None:
    session_dir.mkdir(parents=True)
    entries = [
        {"type": "session", "id": "s1"},
        {"type": "message", "message": {"role": "user", "content": "go"}},
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "toolCall", "id": "c1", "name": "mcp__ade_tools__validate_tabular",
             "arguments": {"run_dir": "/workspace/r", "target_col": "y"}},
        ]}},
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "c1", "content": []}},
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "toolCall", "id": "c2", "name": "bash", "arguments": {"command": "ls"}},
        ]}},
    ]
    (session_dir / "s1.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n")


class PiSessionTests(unittest.TestCase):
    def test_tool_calls_in_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            session_dir = Path(temp_dir) / ".pi-sessions"
            _pi_session(session_dir)
            self.assertEqual(
                [
                    {"tool": "mcp__ade_tools__validate_tabular",
                     "arguments": {"run_dir": "/workspace/r", "target_col": "y"}},
                    {"tool": "bash", "arguments": {"command": "ls"}},
                ],
                pi_tool_calls(session_dir),
            )

    def test_close_writes_transcript_and_removes_sessions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            _pi_session(out / ".pi-sessions")
            PiHarness(PiSettings(project_root=out)).close(SimpleNamespace(output_dir=out))
            self.assertFalse((out / ".pi-sessions").exists())
            self.assertIn("validate_tabular", (out / AGENT_TRANSCRIPT_NAME).read_text())

    def test_close_without_session_is_harmless(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            PiHarness(PiSettings(project_root=out)).close(SimpleNamespace(output_dir=out))
            self.assertFalse((out / AGENT_TRANSCRIPT_NAME).exists())


class OpencodeSessionTests(unittest.TestCase):
    def test_saved_session_reports_tool_calls(self):
        part = SimpleNamespace(
            type="tool", id="p1", tool="ade-tools_validate_image",
            state=SimpleNamespace(status="completed", title=None,
                                  input={"run_dir": "/workspace/r", "target_col": "case"}),
        )
        message = SimpleNamespace(info=SimpleNamespace(role="assistant", id="m1"), parts=[part])
        client = SimpleNamespace(session=SimpleNamespace(messages=lambda session_id: [message]))
        with tempfile.TemporaryDirectory() as temp_dir:
            saved = save_session_messages(client, "s1", Path(temp_dir))
        self.assertEqual(
            [{"tool": "ade-tools_validate_image",
              "arguments": {"run_dir": "/workspace/r", "target_col": "case"}}],
            saved["tool_calls"],
        )


if __name__ == "__main__":
    unittest.main()
