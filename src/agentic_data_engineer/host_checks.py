"""Re-run the agent's validation tools on the host after the agent finishes.

The agent declares the validator calls it used in ``validation.json``::

    {
      "modality": "tabular",
      "checks": [
        {"tool": "validate_tabular",
         "arguments": {"target_col": "failure", "task_type": "classification"}}
      ]
    }

The host replays them against the same MCP server (``run_dir`` is always set by
the host), adds the checks that always apply, and returns the problems so the
pipeline can hand them back to the agent.
"""

import csv
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import VALIDATION_PLAN_NAME, CheckError

MODALITIES = ("tabular", "image", "audio", "document", "multimodal")
MODALITY_TOOLS = {"tabular": "validate_tabular", "image": "validate_image", "audio": "validate_audio"}
ALLOWED_TOOLS = (
    "check_split_manifests",
    "validate_tabular",
    "validate_image",
    "validate_audio",
    "validate_series",
    "validate_augmentation",
)
SERIES_COLUMN = "series_file_name"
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


def read_plan(output_dir: Path) -> tuple[dict | None, list[str]]:
    """Load and check validation.json; returns (plan, problems)."""
    path = Path(output_dir) / VALIDATION_PLAN_NAME
    if not path.is_file():
        return None, [
            f"{VALIDATION_PLAN_NAME} is missing: list the validator calls you ran "
            "(see the system prompt, section Validate)."
        ]
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"{VALIDATION_PLAN_NAME} is not valid JSON: {exc}"]
    problems = []
    if not isinstance(plan, dict) or not isinstance(plan.get("checks"), list):
        return None, [f'{VALIDATION_PLAN_NAME} must be an object with a "checks" list.']
    if plan.get("modality") not in MODALITIES:
        problems.append(f'{VALIDATION_PLAN_NAME}: "modality" must be one of {list(MODALITIES)}.')
    for index, check in enumerate(plan["checks"]):
        if not isinstance(check, dict) or check.get("tool") not in ALLOWED_TOOLS:
            problems.append(f"{VALIDATION_PLAN_NAME}: checks[{index}].tool must be one of {list(ALLOWED_TOOLS)}.")
        elif not isinstance(check.get("arguments", {}), dict):
            problems.append(f"{VALIDATION_PLAN_NAME}: checks[{index}].arguments must be an object.")
    return plan, problems


def required_tools(plan: Mapping[str, Any], *, augmentation: bool) -> list[str]:
    """Validator tools a plan must declare for its modality (and augmentation)."""
    modality = plan.get("modality")
    tools = []
    if modality in MODALITY_TOOLS:
        tools.append(MODALITY_TOOLS[modality])
    if augmentation and modality in ("tabular", "image", "audio"):
        tools.append("validate_augmentation")
    return tools


def run_host_checks(
    runner,
    output_dir: Path,
    *,
    augmentation: bool,
    tool_run_dir: str | None = None,
) -> tuple[list[str], list[dict]]:
    """
    Replay the declared checks plus the mandatory ones; returns (problems, records).

    ``output_dir`` is the host run folder (``validation.json`` is read there);
    ``tool_run_dir`` is the same folder as the MCP server sees it
    (``/workspace/...``), defaulting to the host path.
    """
    output_dir = Path(output_dir).resolve()
    tool_run_dir = tool_run_dir or str(output_dir)
    plan, problems = read_plan(output_dir)
    if plan is None:
        return problems, []
    declared: Sequence[dict] = [c for c in plan["checks"] if isinstance(c, dict) and c.get("tool") in ALLOWED_TOOLS]
    names = [c["tool"] for c in declared]
    multimodal = plan.get("modality") == "multimodal"
    if multimodal and not set(names) & set(MODALITY_TOOLS.values()):
        problems.append(
            f"{VALIDATION_PLAN_NAME}: a multimodal run must declare the validator of every included modality."
        )
    required = required_tools(plan, augmentation=augmentation)
    if SERIES_COLUMN in _manifest_columns(output_dir):
        required.append("validate_series")
    for tool in required:
        if tool not in names:
            problems.append(f"{VALIDATION_PLAN_NAME} does not declare the required {tool} call.")
    calls = [{"tool": "check_split_manifests", "arguments": {}}]
    calls += [c for c in declared if c["tool"] != "check_split_manifests"]
    records = []
    for call in calls:
        arguments = {**call.get("arguments", {}), "run_dir": tool_run_dir}
        record = {"tool": call["tool"], "arguments": {k: v for k, v in arguments.items() if k != "run_dir"}}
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
