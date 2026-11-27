"""Translate a mounted harness request into one Pi JSON-mode invocation."""

import json
import os
import subprocess
import sys
from pathlib import Path


# MCP validation tools of the ade-tools server (/etc/pi/mcp.json, exposure
# "direct"). Pi names them mcp__ade_tools__<tool>; --tools must match them,
# otherwise MCP tools are never declared to the model.
ADE_TOOLS = "mcp__ade_tools__*"


def main() -> int:
    """Read the mounted request file, run Pi once in JSON mode and return its exit code."""
    request_path = Path(os.environ["PI_REQUEST_FILE"]).resolve()
    output_root = Path(os.environ["ADE_OUTPUT_DIR"]).resolve()
    try:
        request_path.relative_to(output_root)
    except ValueError as exc:
        raise ValueError("PI_REQUEST_FILE must be inside ADE_OUTPUT_DIR") from exc

    request = json.loads(request_path.read_text(encoding="utf-8"))
    # The request (system prompt, model) is harness input, not part of the
    # task; remove it before Pi starts so the agent never finds it in its run
    # folder. The host keeps its own copy until the turn ends.
    request_path.unlink(missing_ok=True)
    session_dir = Path(request["session_dir"]).resolve()
    try:
        session_dir.relative_to(output_root)
    except ValueError as exc:
        raise ValueError("Pi session_dir must be inside ADE_OUTPUT_DIR") from exc
    session_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "pi",
        "--mode",
        "json",
        "--provider",
        request["provider_id"],
        "--model",
        request["model_id"],
        "--session-dir",
        str(session_dir),
        "--no-context-files",
        "--no-extensions",
        # Only the built-in MCP extension (no discovery, no codemode/tool search).
        "-e",
        "builtin:mcp",
        "--no-skills",
        # Explicit skill paths still load with --no-skills (no other discovery).
        "--skill",
        "/etc/pi/skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-approve",
        "--tools",
        "read,bash,edit,write,grep,find,ls," + ADE_TOOLS,
        "--system-prompt",
        request["system_prompt"],
    ]
    if request.get("continue_session"):
        command.append("--continue")
    command.append(request["task_prompt"])

    print(
        json.dumps(
            {
                "type": "harness_status",
                "status": "starting_pi_process",
                "provider": request["provider_id"],
                "model": request["model_id"],
            }
        ),
        flush=True,
    )
    # Compose runs without a TTY but may leave stdin open. Pi treats any
    # non-TTY stdin as piped prompt content and waits for EOF before it creates
    # the session. The harness passes prompts as arguments, so close stdin
    # explicitly to prevent that pre-session deadlock.
    completed = subprocess.run(command, check=False, stdin=subprocess.DEVNULL)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
