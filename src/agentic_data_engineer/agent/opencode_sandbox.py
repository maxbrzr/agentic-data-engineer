"""Start, check and stop the OpenCode sandbox container for one run directory."""

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from .provider_env import (
    PROVIDER_ENV_REQUIREMENTS,
    require_provider_environment,
)

AttestationReader = Callable[[str, Path], dict[str, Any]]
CommandRunner = Callable[..., Any]

PROBE_PREFIX = ".opencode-sandbox-live-probe-"

MANAGED_OPENCODE_URLS = {
    "http://127.0.0.1:54321",
    "http://localhost:54321",
}


def read_sandbox_attestation(
    url: str,
    expected_output_dir: Path,
) -> dict[str, Any]:
    """Read the attestation and prove its output bind reaches the host."""
    with urlopen(url, timeout=2) as response:
        marker = json.load(response)
    if not isinstance(marker, dict):
        raise TypeError("sandbox attestation must be a JSON object")
    output_value = marker.get("output_dir")
    probe_name = marker.get("probe_name")
    probe_token = marker.get("probe_token")
    if (
        not isinstance(output_value, str)
        or not isinstance(probe_token, str)
        or re.fullmatch(r"[0-9a-f]{32}", probe_token) is None
        or probe_name != PROBE_PREFIX + probe_token
    ):
        raise ValueError("sandbox attestation has no valid live-mount probe")

    output_dir = Path(output_value).resolve()
    expected_output_dir = expected_output_dir.resolve()
    if output_dir != expected_output_dir and not _is_within(
        expected_output_dir,
        output_dir,
    ):
        raise ValueError(
            f"sandbox output mount is {output_dir}, which does not contain "
            f"the requested output {expected_output_dir}"
        )

    probe_path = output_dir / probe_name
    try:
        observed_token = probe_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            "sandbox output bind is stale: the container probe did not reach "
            f"the host path {probe_path}"
        ) from exc
    finally:
        probe_path.unlink(missing_ok=True)

    if observed_token != probe_token:
        raise ValueError(
            "sandbox output bind is stale: host and container probe tokens differ"
        )
    return marker


def _is_within(path: Path, parent: Path) -> bool:
    """Whether ``path`` is ``parent`` or inside it."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


@dataclass(slots=True)
class OpencodeSandboxManager:
    """Ensure that the local Compose sandbox mounts exactly one run directory."""

    project_root: Path
    base_url: str = "http://127.0.0.1:54321"
    attestation_url: str | None = None
    attestation_reader: AttestationReader = read_sandbox_attestation
    command_runner: CommandRunner = subprocess.run

    def __post_init__(self) -> None:
        """Resolve the project root and derive the attestation URL from the server URL."""
        self.project_root = self.project_root.expanduser().resolve()
        self.base_url = self.base_url.rstrip("/")
        if self.base_url not in MANAGED_OPENCODE_URLS:
            raise ValueError(
                "OpenCode is Docker-only and must use the local Compose endpoint "
                "http://127.0.0.1:54321."
            )
        if self.attestation_url is None:
            self.attestation_url = (
                self.base_url.replace(":54321", ":54322")
                + "/agentic-data-engineer-sandbox.json"
            )

    def ensure(
        self,
        example_key: str,
        output_dir: Path,
        *,
        data_dir_name: str | None = None,
        required_provider: str | None = None,
    ) -> None:
        """Start or switch the sandbox unless it already mounts this run directory."""
        self._require_provider_environment(required_provider)
        data_dir_name = data_dir_name or example_key
        output_dir = output_dir.expanduser().resolve()
        if self._matches(
            example_key,
            output_dir,
            data_dir_name=data_dir_name,
            required_provider=required_provider,
        ):
            print(f"OpenCode sandbox already matches {output_dir}.")
            return

        launcher = self.project_root / "scripts" / "opencode"
        if not launcher.is_file():
            raise RuntimeError(
                "Cannot manage the OpenCode sandbox because the launcher does "
                f"not exist: {launcher}"
            )

        print(f"Starting OpenCode sandbox for {example_key} run {output_dir.name}...")
        try:
            self.command_runner(
                [str(launcher), "start", example_key, str(output_dir), data_dir_name],
                cwd=self.project_root,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                f"Failed to start the OpenCode sandbox for {example_key!r}. "
                "Confirm that Docker Desktop is running and retry."
            ) from exc

        if not self._matches(
            example_key,
            output_dir,
            data_dir_name=data_dir_name,
            required_provider=required_provider,
        ):
            raise RuntimeError(
                "The OpenCode sandbox started, but its output bind did not pass "
                f"the host visibility check for {example_key!r}."
            )

    def stop(self, example_key: str) -> None:
        """Stop and remove the OpenCode container (``scripts/opencode stop``)."""
        launcher = self.project_root / "scripts" / "opencode"
        try:
            self.command_runner([str(launcher), "stop", example_key], cwd=self.project_root, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Could not stop the OpenCode sandbox: {exc}")

    def data_dir_name(self, data_dir: Path) -> str:
        """
        Name of the folder under data/ to mount: the one containing ``data_dir``.

        dcat-ap-hub downloads into ``data/<key>/<title>/``, so the mount is the
        top-level folder, as for the Pi harness.
        """
        data_root = (self.project_root / "data").resolve()
        try:
            return Path(data_dir).resolve().relative_to(data_root).parts[0]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Dataset folder {data_dir} is not inside {data_root}") from exc

    def _matches(
        self,
        example_key: str,
        expected_output: Path,
        *,
        data_dir_name: str | None = None,
        required_provider: str | None = None,
    ) -> bool:
        """Whether the running container already mounts this run directory and data folder."""
        expected_data = (
            self.project_root / "data" / (data_dir_name or example_key)
        ).resolve()
        try:
            marker = self.attestation_reader(
                str(self.attestation_url),
                expected_output,
            )
        except Exception:
            return False

        configured_providers = marker.get("configured_providers", [])
        expected_config_sha256 = self._expected_config_sha256()
        provider_ready = (
            required_provider not in PROVIDER_ENV_REQUIREMENTS
            or (
                isinstance(configured_providers, list)
                and required_provider in configured_providers
            )
        )
        return (
            marker.get("example_key") == example_key
            and self._path(marker.get("data_root")) == expected_data
            and self._path(marker.get("output_dir")) == expected_output
            and marker.get("data_read_only") is True
            and marker.get("output_writable") is True
            and (
                expected_config_sha256 is None
                or marker.get("opencode_config_sha256")
                == expected_config_sha256
            )
            and provider_ready
        )

    def _expected_config_sha256(self) -> str | None:
        """Hash of ``docker/opencode/opencode.json``, so config changes restart the container."""
        config_path = self.project_root / "docker" / "opencode" / "opencode.json"
        if not config_path.is_file():
            return None
        return hashlib.sha256(config_path.read_bytes()).hexdigest()

    def _require_provider_environment(self, provider: str | None) -> None:
        """Fail early when the provider's API key is missing from ``.env``."""
        require_provider_environment(self.project_root, provider)

    @staticmethod
    def _path(value: Any) -> Path | None:
        """Resolve a marker value to a path, or None."""
        if not isinstance(value, str) or not value:
            return None
        return Path(value).resolve()
