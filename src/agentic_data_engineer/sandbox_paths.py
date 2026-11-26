"""Host ↔ container path mapping for the agent sandboxes and the MCP server.

Every container mounts the workspace's ``data/`` and ``output/`` folders under
the neutral root ``/workspace`` (``data/<dir>`` → ``/workspace/data/<dir>``,
``output/<key>/runs/<run>`` → ``/workspace/output/<key>/runs/<run>``), so
prompts, tool calls and logs never contain the host's absolute paths.
"""

from pathlib import Path, PurePosixPath

SANDBOX_ROOT = PurePosixPath("/workspace")


def to_sandbox(path: Path | str, workspace_root: Path) -> str:
    """Container path of a host path inside the workspace."""
    relative = Path(path).resolve().relative_to(Path(workspace_root).resolve())
    return str(SANDBOX_ROOT.joinpath(*relative.parts))


def to_host(path: str, workspace_root: Path) -> Path:
    """Host path of a container path below ``/workspace``."""
    relative = PurePosixPath(path).relative_to(SANDBOX_ROOT)
    return Path(workspace_root).resolve().joinpath(*relative.parts)


def is_sandbox_path(path: str) -> bool:
    """Whether ``path`` is a container path below ``/workspace``."""
    try:
        PurePosixPath(path).relative_to(SANDBOX_ROOT)
    except ValueError:
        return False
    return True
