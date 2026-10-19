"""Pi harness: runs the Pi coding agent in a disposable Docker container per turn.

Each turn is one ``scripts/pi run`` (``docker compose run --rm``). The session
is stored in the run directory, so continuations and host feedback resume it
with ``--continue``. JSON events are streamed to ``agent.log``; the final
session is rendered to ``transcript.md``.
"""

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ..augmentation_output import augmentation_audit_error
from ..contracts import (
    AGENT_LOG_NAME,
    AGENT_TRANSCRIPT_NAME,
    AgentRequest,
    AgentRunResult,
    ModelConfig,
)
from .pi_transcript import build_pi_transcript, pi_tool_calls
from .provider_env import require_provider_environment

CommandRunner = Callable[..., Any]
Sleeper = Callable[[float], None]

# Pi events left out of agent.log: streaming deltas and repeated copies of
# messages that message_end / tool_execution_end already carry.
LOG_DROPPED_EVENTS = frozenset(
    {"message_update", "tool_execution_update", "message_start", "turn_end"}
)
# Longer strings in agent.log are cut; the transcript keeps the full text.
LOG_TEXT_LIMIT = 2000
# Pi session files in the run folder; needed only while the run continues.
SESSION_DIR_NAME = ".pi-sessions"

TRANSIENT_PROVIDER_MARKERS = (
    "no provider available",
    "rate limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "overloaded",
    "connection error",
    "connection reset",
    "timed out",
    "timeout",
    "status code: 429",
    "status code: 502",
    "status code: 503",
    "status code: 504",
)

def _shorten(value: Any) -> Any:
    """Cut every string longer than ``LOG_TEXT_LIMIT``, recursively."""
    if isinstance(value, str) and len(value) > LOG_TEXT_LIMIT:
        cut = len(value) - LOG_TEXT_LIMIT
        return value[:LOG_TEXT_LIMIT] + f"… [{cut} more characters; full text in {AGENT_TRANSCRIPT_NAME}]"
    if isinstance(value, dict):
        return {key: _shorten(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shorten(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class PiSettings:
    """Timeouts, retry and continuation limits for the Pi harness."""
    project_root: Path
    timeout_seconds: float = 1200
    # Reasoning models can stay silent for minutes before replying; a stall
    # restarts the session from scratch, so wait long enough not to lose work.
    stall_timeout_seconds: float = 300
    max_continuations: int = 2
    max_provider_retries: int = 2
    retry_backoff_seconds: float = 2.0

    def __post_init__(self) -> None:
        """Resolve the project root to an absolute path."""
        object.__setattr__(
            self,
            "project_root",
            self.project_root.expanduser().resolve(),
        )
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.stall_timeout_seconds <= 0:
            raise ValueError("stall_timeout_seconds must be positive")
        if self.stall_timeout_seconds > self.timeout_seconds:
            raise ValueError("stall_timeout_seconds cannot exceed timeout_seconds")
        if self.max_continuations < 0:
            raise ValueError("max_continuations must be non-negative")
        if self.max_provider_retries < 0:
            raise ValueError("max_provider_retries must be non-negative")
        if self.retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative")


class PiHarness:
    """Pi adapter that executes each task in a restricted one-shot container."""

    def __init__(
        self,
        settings: PiSettings,
        *,
        command_runner: CommandRunner | None = None,
        sleeper: Sleeper = sleep,
    ) -> None:
        """Create the harness; ``command_runner`` replaces the streaming runner in tests."""
        self.settings = settings
        self._command_runner = command_runner
        self._sleeper = sleeper
        self._progress_channel: str | None = None
        # Last Pi session id per run folder, for the transcript written at close.
        self._run_ids: dict[Path, str] = {}

    @property
    def name(self) -> str:
        """Harness name recorded in provenance."""
        return "pi"

    def run(self, request: AgentRequest, model: ModelConfig) -> AgentRunResult:
        """Start a new Pi session with the task prompt and drive it until the outputs exist."""
        request.output_dir.mkdir(parents=True, exist_ok=True)
        launcher = self.settings.project_root / "scripts" / "pi"
        if not launcher.is_file():
            raise RuntimeError(f"Pi container launcher does not exist: {launcher}")
        self._require_provider_environment(model.provider_id)
        return self._drive(launcher, request, model, request.task_prompt, resume_from=None)

    def resume(
        self,
        request: AgentRequest,
        model: ModelConfig,
        previous: AgentRunResult,
        message: str,
    ) -> AgentRunResult:
        """Continue the stored Pi session with ``message`` (host feedback)."""
        launcher = self.settings.project_root / "scripts" / "pi"
        self._require_provider_environment(model.provider_id)
        return self._drive(launcher, request, model, message, resume_from=previous)

    def close(self, request: AgentRequest) -> None:
        """
        Delete the Pi session files once the run, feedback rounds included, is over.

        Every turn runs in its own ``--rm`` container, so there is no container
        to stop. ``.pi-sessions/`` is only needed to continue the session; its
        content stays in ``transcript.md`` and ``agent.log``. The
        transcript is written again first, so a run that failed before writing
        it does not lose the conversation.
        """
        session_dir = request.output_dir / SESSION_DIR_NAME
        if any(session_dir.glob("*.jsonl")):
            transcript = build_pi_transcript(session_dir, self._run_ids.get(request.output_dir, "unknown"))
            (request.output_dir / AGENT_TRANSCRIPT_NAME).write_text(transcript, encoding="utf-8")
        shutil.rmtree(session_dir, ignore_errors=True)

    def _drive(
        self,
        launcher: Path,
        request: AgentRequest,
        model: ModelConfig,
        first_prompt: str,
        *,
        resume_from: AgentRunResult | None,
    ) -> AgentRunResult:
        """
        Run Pi turns until the required outputs exist or continuations run out.

        The first turn sends ``first_prompt``; later turns send a continuation
        prompt listing what is missing. With ``resume_from`` the existing session
        is continued and the earlier log is kept. Writes ``agent.log`` and
        ``transcript.md`` and returns the run result.
        """
        session_dir = request.output_dir / SESSION_DIR_NAME
        log_path = request.output_dir / AGENT_LOG_NAME
        event_chunks: list[str] = []
        run_id: str | None = None
        message_id: str | None = None
        if resume_from is not None:
            previous_log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
            event_chunks.append(previous_log + "\n[harness] Host checks failed; resuming the session with feedback.\n")
            run_id = resume_from.run_id
            message_id = resume_from.message_id
        missing = self._missing_outputs(request)

        for continuation in range(self.settings.max_continuations + 1):
            prompt = (
                first_prompt
                if continuation == 0
                else self._continuation_prompt(request.agent_output_dir, missing)
            )
            request_path = request.output_dir / f".pi-request-{uuid4().hex}.json"
            request_text = (
                json.dumps(
                    {
                        "provider_id": model.provider_id,
                        "model_id": model.model_id,
                        "model_parameters": dict(model.parameters),
                        "system_prompt": request.system_prompt,
                        "task_prompt": prompt,
                        # Container path; the runner checks it is inside the run folder.
                        "session_dir": f"{request.agent_output_dir}/{SESSION_DIR_NAME}",
                        "continue_session": continuation > 0 or resume_from is not None,
                    }
                )
            )

            try:
                completed = self._run_with_provider_retries(
                    launcher,
                    request,
                    request_path,
                    request_text,
                    continuation,
                    event_chunks,
                )
            finally:
                request_path.unlink(missing_ok=True)

            parsed_id, parsed_message_id, _ = self._parse_events(
                completed.stdout or ""
            )
            answered = self._answering_models(completed.stdout or "")
            unexpected = answered - {(model.provider_id, model.model_id)}
            if unexpected:
                raise ValueError(
                    f"Pi model mismatch: requested {model.provider_id}/{model.model_id}, "
                    f"but {', '.join(f'{p}/{m}' for p, m in sorted(unexpected))} answered."
                )
            run_id = parsed_id or run_id
            if run_id:
                self._run_ids[request.output_dir] = run_id
            message_id = parsed_message_id or message_id
            missing = self._missing_outputs(request)
            if not missing:
                break
            if continuation < self.settings.max_continuations:
                event_chunks.append(
                    "\n[harness] Pi became idle with missing artifacts; "
                    f"starting continuation {continuation + 1}/"
                    f"{self.settings.max_continuations}: {missing}\n"
                )

        run_id = run_id or f"pi-{uuid4().hex}"
        run_log = request.output_dir / AGENT_LOG_NAME
        run_log.write_text("".join(event_chunks), encoding="utf-8")
        if missing:
            raise ValueError(
                f"Pi run {run_id!r} exhausted "
                f"{self.settings.max_continuations} continuation attempts; "
                f"required host artifacts are still missing: {missing}. "
                f"See {run_log}."
            )

        report = request.output_dir / AGENT_TRANSCRIPT_NAME
        report.write_text(build_pi_transcript(session_dir, run_id), encoding="utf-8")
        artifacts = tuple(
            sorted(
                (path for path in request.output_dir.rglob("*") if path.is_file()),
                key=str,
            )
        )
        return AgentRunResult(
            harness=self.name,
            run_id=run_id,
            message_id=message_id,
            output_dir=request.output_dir,
            artifacts=artifacts,
            metadata={
                "run_log": str(run_log),
                "report": str(report),
                "provider_id": model.provider_id,
                "model_id": model.model_id,
            },
            tool_calls=tuple(pi_tool_calls(session_dir)),
        )

    def _run_with_provider_retries(
        self,
        launcher: Path,
        request: AgentRequest,
        request_path: Path,
        request_text: str,
        continuation: int,
        event_chunks: list[str],
    ) -> Any:
        """
        Run one Pi container turn, retrying transient provider errors with backoff.

        The container's runner deletes the request file as soon as it has read
        it (the agent must not see it), so it is written again before every
        attempt.
        """
        for provider_attempt in range(self.settings.max_provider_retries + 1):
            request_path.write_text(request_text, encoding="utf-8")
            try:
                command = [
                    str(launcher),
                    "run",
                    request.dataset.spec.key,
                    self._mounted_data_dir_name(request.dataset.data_dir),
                    str(request_path),
                ]
                if self._command_runner is None:
                    completed = self._run_streaming(
                        command,
                        request.output_dir / AGENT_LOG_NAME,
                    )
                else:
                    completed = self._command_runner(
                        command,
                        cwd=self.settings.project_root,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=self.settings.timeout_seconds,
                    )
            except (OSError, subprocess.TimeoutExpired) as exc:
                error_text = str(exc)
                completed = None
            else:
                stdout = completed.stdout or ""
                stderr = completed.stderr or ""
                event_chunks.append(
                    f"\n[harness] turn={continuation + 1} "
                    f"provider_attempt={provider_attempt + 1}\n"
                    f"{stdout}{stderr}"
                )
                event_error = self._event_error(stdout)
                if completed.returncode == 0 and event_error is None:
                    return completed
                error_text = event_error or f"{stdout}\n{stderr}".strip()

            if (
                provider_attempt < self.settings.max_provider_retries
                and self._is_transient_provider_error(error_text)
            ):
                delay = self.settings.retry_backoff_seconds * (2**provider_attempt)
                event_chunks.append(
                    "\n[harness] Transient provider error; retrying in "
                    f"{delay:g}s: {error_text}\n"
                )
                self._append_live_note(
                    request.output_dir,
                    "Transient Pi/provider failure; retrying in "
                    f"{delay:g}s: {error_text}",
                )
                print(
                    "[pi] transient failure; retrying provider call in "
                    f"{delay:g}s: {error_text}",
                    file=sys.stderr,
                    flush=True,
                )
                self._sleeper(delay)
                continue
            failure = (
                "Pi container execution failed. Confirm Docker Desktop is "
                f"running and inspect the provider response: {error_text}"
            )
            self._append_live_note(request.output_dir, failure)
            raise RuntimeError(failure)
        raise AssertionError("provider retry loop did not return or raise")

    def _run_streaming(
        self,
        command: list[str],
        live_log_path: Path | None = None,
    ) -> subprocess.CompletedProcess:
        """Run Compose while retaining JSONL and exposing concise live progress."""
        process = subprocess.Popen(
            command,
            cwd=self.settings.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert process.stdout is not None
        assert process.stderr is not None
        lines: queue.Queue[tuple[str, str | None]] = queue.Queue()

        def read_stream(name: str, stream) -> None:
            """Forward lines from one container stream into the shared queue."""
            try:
                for line in iter(stream.readline, ""):
                    lines.put((name, line))
            finally:
                lines.put((name, None))

        readers = (
            Thread(target=read_stream, args=("stdout", process.stdout), daemon=True),
            Thread(target=read_stream, args=("stderr", process.stderr), daemon=True),
        )
        for reader in readers:
            reader.start()

        captured = {"stdout": [], "stderr": []}
        closed: set[str] = set()
        started = monotonic()
        last_output = started
        pi_process_started = False
        live_log = (
            live_log_path.open("a", encoding="utf-8", buffering=1)
            if live_log_path is not None
            else None
        )
        if live_log is not None:
            live_log.write("\n[harness] Starting Pi container invocation.\n")
        try:
            while len(closed) < 2:
                now = monotonic()
                if now - started > self.settings.timeout_seconds:
                    raise subprocess.TimeoutExpired(
                        command,
                        self.settings.timeout_seconds,
                        output="".join(captured["stdout"]),
                        stderr="".join(captured["stderr"]),
                    )
                if (
                    pi_process_started
                    and now - last_output > self.settings.stall_timeout_seconds
                ):
                    raise subprocess.TimeoutExpired(
                        command,
                        self.settings.stall_timeout_seconds,
                        output="".join(captured["stdout"]),
                        stderr=(
                            "".join(captured["stderr"])
                            + "\nPi emitted no events or container output during "
                            f"the {self.settings.stall_timeout_seconds:g}s stall "
                            "timeout."
                        ),
                    )
                try:
                    stream_name, line = lines.get(timeout=0.5)
                except queue.Empty:
                    continue
                if line is None:
                    closed.add(stream_name)
                    continue
                last_output = monotonic()
                if stream_name == "stdout":
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        pass
                    else:
                        if event.get("type") == "harness_status":
                            pi_process_started = True
                self._show_progress(stream_name, line)
                retained_line = self._retained_log_line(stream_name, line)
                if retained_line is not None:
                    captured[stream_name].append(retained_line)
                    if live_log is not None:
                        live_log.write(retained_line)
        except BaseException:
            self._terminate_process_group(process)
            raise
        finally:
            for reader in readers:
                reader.join(timeout=1)
            process.stdout.close()
            process.stderr.close()
            if live_log is not None:
                live_log.close()

        return_code = process.wait()
        return subprocess.CompletedProcess(
            command,
            return_code,
            stdout="".join(captured["stdout"]),
            stderr="".join(captured["stderr"]),
        )

    @staticmethod
    def _terminate_process_group(process: subprocess.Popen) -> None:
        """Stop a running Pi process and its children (SIGTERM, then SIGKILL)."""
        if process.poll() is not None:
            return

        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return

        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _show_progress(self, stream_name: str, line: str) -> None:
        """Print a compact, human-readable line for one Pi event or container message."""
        if stream_name == "stderr":
            print(f"[pi-container] {line.rstrip()}", file=sys.stderr, flush=True)
            return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            print(f"[pi-container] {line.rstrip()}", flush=True)
            return
        event_type = event.get("type")
        if event_type == "harness_status":
            print(
                "[pi] process starting: "
                f"{event.get('provider', 'unknown')}/"
                f"{event.get('model', 'unknown')}",
                flush=True,
            )
        elif event_type == "session":
            print(f"[pi] session {event.get('id', 'unknown')} started", flush=True)
        elif event_type == "message_start":
            message = event.get("message", {})
            if isinstance(message, dict) and message.get("role") == "assistant":
                print("[pi] waiting for model response", flush=True)
        elif event_type == "message_update":
            update = event.get("assistantMessageEvent", {})
            if not isinstance(update, dict):
                return
            update_type = update.get("type")
            delta = update.get("delta")
            if update_type in {"text_start", "thinking_start"}:
                self._progress_channel = str(update_type).removesuffix("_start")
                print(f"[pi:{self._progress_channel}] ", end="", flush=True)
            elif update_type in {"text_delta", "thinking_delta"}:
                if isinstance(delta, str):
                    print(delta, end="", flush=True)
            elif update_type in {"text_end", "thinking_end"}:
                print(flush=True)
                self._progress_channel = None
            elif update_type == "toolcall_start":
                self._progress_channel = "toolcall"
                print("[pi:toolcall] ", end="", flush=True)
            elif update_type == "toolcall_delta":
                if isinstance(delta, str):
                    print(delta, end="", flush=True)
            elif update_type == "toolcall_end":
                print(flush=True)
                self._progress_channel = None
        elif event_type == "tool_execution_start":
            tool_name = event.get("toolName", "unknown")
            arguments = event.get("args")
            detail = self._display_value(arguments)
            suffix = f" {detail}" if detail else ""
            print(f"[pi] tool: {tool_name}{suffix}", flush=True)
        elif event_type == "tool_execution_end":
            status = "failed" if event.get("isError") else "done"
            print(
                f"[pi] tool {event.get('toolName', 'unknown')}: {status}",
                flush=True,
            )
        elif event_type == "agent_end":
            print("[pi] agent turn finished", flush=True)

    @staticmethod
    def _retained_log_line(stream_name: str, line: str) -> str | None:
        """
        Keep a compact JSON event log; the full session is in ``transcript.md``.

        Pi repeats every message and tool result in several events
        (``message_start``, ``message_end``, ``turn_end``, ``agent_end``).
        Only the events the harness needs are kept (session, tool calls and
        results, assistant ``message_end``), with long strings cut to a preview.
        """
        if stream_name != "stdout":
            return line
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            return line
        if not isinstance(event, dict):
            return line
        event_type = event.get("type")
        if event_type in LOG_DROPPED_EVENTS:
            return None
        if event_type == "agent_end":
            return json.dumps({"type": "agent_end"}) + "\n"
        if event_type == "message_end":
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                return None  # user and tool-result messages repeat tool_execution_end
        return json.dumps(_shorten(event), ensure_ascii=False) + "\n"

    @staticmethod
    def _display_value(value: Any, *, limit: int = 800) -> str:
        """Shorten a tool argument or result for console display."""
        if value in (None, "", {}, []):
            return ""
        try:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            rendered = str(value)
        rendered = rendered.replace("\n", "\\n")
        if len(rendered) > limit:
            return rendered[: limit - 1] + "…"
        return rendered

    @staticmethod
    def _append_live_note(output_dir: Path, note: str) -> None:
        """Append a ``[harness]`` note to the live ``agent.log``."""
        with (output_dir / AGENT_LOG_NAME).open("a", encoding="utf-8") as stream:
            stream.write(f"\n[harness] {note}\n")

    def _require_provider_environment(self, provider_id: str) -> None:
        """Fail early when the provider's API key is missing from ``.env``."""
        require_provider_environment(self.settings.project_root, provider_id)

    def _mounted_data_dir_name(self, data_dir: Path) -> str:
        """
        Name of the folder under data/ to mount: the one containing ``data_dir``.

        dcat-ap-hub downloads into ``data/<key>/<title>/``, so mounting only
        ``data_dir.name`` would expose a different or missing folder; mount
        ``data/<key>`` instead, as the OpenCode sandbox does.
        """
        data_root = self.settings.project_root / "data"
        try:
            return Path(data_dir).resolve().relative_to(data_root.resolve()).parts[0]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Dataset folder {data_dir} is not inside {data_root}") from exc

    @staticmethod
    def _missing_outputs(request: AgentRequest) -> list[str]:
        """List required artifacts (and augmentation audit problems) not yet on the host."""
        missing = [
            name
            for name in request.required_outputs
            if not (request.output_dir / name).is_file()
        ]
        if request.data_augmentation:
            error = augmentation_audit_error(request.output_dir)
            if error:
                missing.append(
                    f"{error}; export the augmented observations in the train manifest "
                    "and record them in augmentation.csv"
                )
        return missing

    @staticmethod
    def _continuation_prompt(output_dir: str, missing: list[str]) -> str:
        """Prompt for a follow-up turn that names the missing artifacts."""
        return (
            "Continue the same task from the existing files. Pi stopped before "
            f"the host could see these required artifacts in {output_dir}: "
            f"{missing}. Do not restart exploration and do not read complete raw "
            "tables with the read tool. Create the missing artifacts, run the "
            "required validations, and verify that all of these artifacts exist "
            "before finishing."
        )

    @staticmethod
    def _is_transient_provider_error(message: str) -> bool:
        """Whether a provider error message looks temporary (rate limit, 5xx, ...)."""
        normalized = message.lower()
        return any(marker in normalized for marker in TRANSIENT_PROVIDER_MARKERS)

    @staticmethod
    def _parse_events(payload: str) -> tuple[str | None, str | None, str]:
        """Extract session id, last assistant message id and final text from JSON events."""
        run_id = None
        message_id = None
        final_text = ""
        for line in payload.splitlines():
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "session" and isinstance(event.get("id"), str):
                run_id = event["id"]
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            # Pi 1.x calls it responseId (the provider's response id).
            identifier = message.get("id") or message.get("responseId")
            if isinstance(identifier, str):
                message_id = identifier
            text_parts: list[str] = []
            content = message.get("content", [])
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                    ):
                        text_parts.append(part["text"])
            if text_parts:
                final_text = "\n".join(text_parts)
        return run_id, message_id, final_text

    @staticmethod
    def _answering_models(payload: str) -> set[tuple[str, str]]:
        """(provider, model) pairs named by the assistant messages of an event stream."""
        models = set()
        for line in payload.splitlines():
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            message = event.get("message") if isinstance(event, dict) else None
            if (
                isinstance(message, dict)
                and message.get("role") == "assistant"
                and isinstance(message.get("provider"), str)
                and isinstance(message.get("model"), str)
            ):
                models.add((message["provider"], message["model"]))
        return models

    @staticmethod
    def _event_error(payload: str) -> str | None:
        """Return the last error message reported in the JSON event stream, if any."""
        for line in reversed(payload.splitlines()):
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(event, dict):
                continue
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            if message.get("stopReason") != "error":
                continue
            detail = message.get("errorMessage")
            return str(detail or "Pi model provider returned an error")
        return None
