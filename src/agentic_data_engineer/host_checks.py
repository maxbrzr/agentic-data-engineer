"""Re-run the agent's validation tools on the host after the agent finishes.

The agent calls the MCP validators while it works. The harness reports every
tool call of the session (``AgentRunResult.tool_calls``); the host takes the
agent's last call of each validator, replays it against the same MCP server
(``run_dir`` is always set by the host), adds ``check_split_manifests`` and
returns the problems so the pipeline can hand them back to the agent.

Which validators are required follows from the exported manifest, not from a
declaration: each ``<modality>_file_name`` column needs its validator,
a manifest without file columns needs ``validate_tabular``, and augmentation
needs ``validate_augmentation``.
"""

import csv
import json
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .contracts import CheckError

ALLOWED_TOOLS = (
    "check_split_manifests",
    "validate_tabular",
    "validate_image",
    "validate_audio",
    "validate_series",
    "validate_augmentation",
)
# Manifest reference column -> validator it requires.
FILE_COLUMN_TOOLS = {
    "image_file_name": "validate_image",
    "audio_file_name": "validate_audio",
    "series_file_name": "validate_series",
}
FILE_COLUMNS = (*FILE_COLUMN_TOOLS, "document_file_name")
AUGMENTABLE_TOOLS = ("validate_tabular", "validate_image", "validate_audio")
# How the harnesses name the ade-tools MCP server's tools.
TOOL_PREFIXES = ("mcp__ade_tools__", "ade-tools_", "ade_tools_")
DEFAULT_MCP_URL = "http://127.0.0.1:8765/mcp"


class McpCheckRunner:
    """Minimal client for the stateless Streamable HTTP MCP server (JSON-RPC ``tools/call``)."""

    def __init__(self, url: str = DEFAULT_MCP_URL, *, timeout_seconds: float = 900, opener=None) -> None:
        """Point the client at the server's ``/mcp`` endpoint."""
        self.url = url
        self._timeout = timeout_seconds
        self._open = opener or urllib.request.urlopen
        self._next_id = 0

    @property
    def name(self) -> str:
        """Identifies the runner in provenance."""
        return f"mcp:{self.url}"

    def health_url(self) -> str:
        """The server's ``/health`` endpoint next to ``/mcp``."""
        return self.url.rsplit("/", 1)[0] + "/health"

    def available(self) -> bool:
        """Whether the server answers its health check."""
        try:
            with self._open(self.health_url(), timeout=3) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def tool_names(self) -> set[str]:
        """Names of the tools the server offers (``tools/list``); raise ``CheckError`` on errors."""
        message = self._rpc("tools/list", {})
        if "error" in message:
            raise CheckError(f"tools/list: {message['error'].get('message', message['error'])}")
        return {tool.get("name") for tool in message.get("result", {}).get("tools", []) if isinstance(tool, dict)}

    def call(self, tool: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        """Call one MCP tool and return its structured result; raise ``CheckError`` on errors."""
        message = self._rpc("tools/call", {"name": tool, "arguments": dict(arguments)})
        if "error" in message:
            raise CheckError(f"{tool}: {message['error'].get('message', message['error'])}")
        result = message.get("result", {})
        text = " ".join(item.get("text", "") for item in result.get("content", []) if isinstance(item, dict))
        if result.get("isError"):
            raise CheckError(text or f"{tool} failed")
        if isinstance(result.get("structuredContent"), dict):
            return result["structuredContent"]
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckError(f"{tool} returned no JSON result: {text[:200]}") from exc
        return value if isinstance(value, dict) else {"result": value}

    def _rpc(self, method: str, params: Mapping[str, Any]) -> dict:
        """Send one JSON-RPC request and return the decoded response message."""
        self._next_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
            "params": dict(params),
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            method="POST",
        )
        try:
            with self._open(request, timeout=self._timeout) as response:
                body = response.read().decode("utf-8")
                content_type = response.headers.get("Content-Type", "")
        except (OSError, urllib.error.URLError) as exc:
            raise CheckError(f"MCP server unreachable at {self.url}: {exc}") from exc
        return _parse_rpc(body, content_type)


def _parse_rpc(body: str, content_type: str) -> dict:
    """Decode a JSON-RPC response sent as plain JSON or as a server-sent event stream."""
    if "text/event-stream" in content_type:
        data = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
        if not data:
            raise CheckError("Empty event stream from MCP server.")
        return json.loads(data[-1])
    return json.loads(body)


def validator_calls(tool_calls: Iterable[Mapping[str, Any]]) -> list[dict]:
    """
    The agent's last call of each validator, in first-call order.

    Harness prefixes are removed and ``run_dir`` is dropped (the host sets it).
    Calls of one tool with a different ``file_column`` (or, for augmentation,
    ``modality``) are kept apart, so two image columns are both replayed.
    """
    latest: dict[tuple, dict] = {}
    for call in tool_calls:
        tool = normalize_tool_name(call.get("tool"))
        arguments = call.get("arguments")
        if tool not in ALLOWED_TOOLS or tool == "check_split_manifests" or not isinstance(arguments, Mapping):
            continue
        arguments = {key: value for key, value in arguments.items() if key != "run_dir"}
        key = (tool, arguments.get("file_column"), arguments.get("modality"))
        # Updating a key keeps its first position: first-call order, last arguments.
        latest[key] = {"tool": tool, "arguments": arguments}
    return list(latest.values())


def normalize_tool_name(name: Any) -> str:
    """Tool name without the harness's MCP prefix (``mcp__ade_tools__``, ``ade-tools_``)."""
    name = str(name or "")
    for prefix in TOOL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def required_tools(columns: Iterable[str], *, augmentation: bool) -> list[str]:
    """Validators the exported manifest needs, judged by its column names."""
    columns = set(columns)
    tools = [tool for column, tool in FILE_COLUMN_TOOLS.items() if column in columns]
    if not columns & set(FILE_COLUMNS):
        tools.append("validate_tabular")
    if augmentation and set(tools) & set(AUGMENTABLE_TOOLS):
        tools.append("validate_augmentation")
    return tools


def run_host_checks(
    runner,
    output_dir: Path,
    *,
    augmentation: bool,
    tool_calls: Iterable[Mapping[str, Any]] = (),
    tool_run_dir: str | None = None,
) -> tuple[list[str], list[dict]]:
    """
    Replay the agent's validator calls plus the mandatory ones; returns (problems, records).

    ``output_dir`` is the host run folder (its manifest decides the required
    validators); ``tool_calls`` are the session's tool calls from the harness;
    ``tool_run_dir`` is the same folder as the MCP server sees it
    (``/workspace/...``), defaulting to the host path.
    """
    output_dir = Path(output_dir).resolve()
    tool_run_dir = tool_run_dir or str(output_dir)
    declared = validator_calls(tool_calls)
    names = {call["tool"] for call in declared}
    problems = [
        f"you never called {tool} (see the modality skill, section Validation); "
        "call it on the final export and fix what it reports."
        for tool in required_tools(_manifest_columns(output_dir), augmentation=augmentation)
        if tool not in names
    ]
    calls = [{"tool": "check_split_manifests", "arguments": {}}, *declared]
    records = []
    for call in calls:
        arguments = {**call["arguments"], "run_dir": tool_run_dir}
        record = {"tool": call["tool"], "arguments": dict(call["arguments"])}
        try:
            result = runner.call(call["tool"], arguments)
        except CheckError as exc:
            record.update(ok=False, problems=[str(exc)])
        else:
            record.update(ok=bool(result.get("ok")), problems=list(result.get("problems", [])))
            if "not_checked" in result:
                record["not_checked"] = result["not_checked"]
        records.append(record)
        if not record["ok"]:
            detail = "; ".join(map(str, record["problems"])) or "failed without details"
            problems.append(f"{call['tool']}: {detail}")
    return problems, records


def _manifest_columns(output_dir: Path) -> list[str]:
    """Column names of ``train.csv`` or ``train.parquet`` (empty when neither is readable)."""
    csv_path, parquet_path = output_dir / "train.csv", output_dir / "train.parquet"
    try:
        if csv_path.is_file():
            with csv_path.open(encoding="utf-8", newline="") as stream:
                return next(csv.reader(stream), [])
        if parquet_path.is_file():
            import pyarrow.parquet as pq

            return list(pq.read_schema(parquet_path).names)
    except (OSError, UnicodeDecodeError, ValueError):
        return []
    return []
