"""Isolated re-run of ``processor.py`` (and ``augment.py``) in a one-shot Docker container."""

import hashlib
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

from .contracts import ProcessorCheckResult

PROCESSED_DIR_NAME = "processed"
CHECK_DIR_NAME = ".processor-check"
COMPOSE_FILE = "compose.processor.yml"
RUNTIME_REQUIREMENTS = Path("docker") / "processor" / "requirements.txt"


class DockerProcessorChecker:
    """
    Re-run processor.py (and augment.py) in a one-shot container, as dcat-ap-hub would.

    The package files (processor.py, and with augmentation augment.py and the
    vendored ade_augment/) sit at the run folder's top level; the raw files stay
    where they were downloaded. For the check, exactly these are combined into
    one dataset folder of hard links in ``<run>/.processor-check`` (no copy,
    falling back to copies across file systems), mounted read-only at
    ``/dataset``; only ``/dataset/processed`` is writable. The container has no
    network and the same Python packages as the agent sandboxes. A passing
    check means downloading the published dataset and calling
    ``process()`` (and ``augment()``) reproduces the agent's exports byte for
    byte. Generated code never runs on the host.
    """

    def __init__(
        self,
        project_root: Path,
        *,
        timeout_seconds: float = 1800,
        command_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ) -> None:
        """
        Create the checker; ``command_runner`` replaces ``subprocess.run`` in tests.

        One checker serves one CLI call: the first check builds the processor
        image, later checks reuse it.
        """
        self._project_root = Path(project_root).expanduser().resolve()
        self._timeout_seconds = timeout_seconds
        self._run = command_runner
        self._built = False

    @property
    def name(self) -> str:
        """Checker name recorded in provenance."""
        return "docker-processor-check"

    def check(
        self,
        package_files: Mapping[str, Path],
        expected: Mapping[str, Path],
        *,
        raw_dir: Path | None = None,
    ) -> ProcessorCheckResult:
        """Re-run raw files + package files in the container and compare the expected files byte for byte."""
        package_files = {name: Path(path).resolve() for name, path in package_files.items()}
        if "processor.py" not in package_files:
            raise ValueError("The package has no processor.py.")
        workdir = package_files["processor.py"].parent / CHECK_DIR_NAME
        shutil.rmtree(workdir, ignore_errors=True)
        dataset = workdir / "dataset"
        processed = workdir / PROCESSED_DIR_NAME
        try:
            if raw_dir is not None:
                _link_tree(Path(raw_dir).resolve(), dataset, skip={PROCESSED_DIR_NAME})
            # Package files win over raw files of the same name.
            for name, source in package_files.items():
                if source.is_dir():
                    _link_tree(source, dataset / name, overwrite=True)
                else:
                    _link_file(source, dataset / name, overwrite=True)
            (dataset / PROCESSED_DIR_NAME).mkdir(exist_ok=True)  # mount point
            processed.mkdir()
            environment = {
                **os.environ,
                "DATASET_DIR": str(dataset),
                "OUTPUT_DIR": str(processed),
                "ADE_UID": str(os.getuid()),
                "ADE_GID": str(os.getgid()),
            }
            command = [
                "docker", "compose", "-f", COMPOSE_FILE,
                "run", "--rm", *([] if self._built else ["--build"]), "processor",
            ]
            completed = self._run(
                command,
                cwd=self._project_root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
            if completed.returncode != 0:
                output = f"{completed.stdout or ''}{completed.stderr or ''}".strip()
                raise ValueError(
                    "processor.py failed when re-run in isolation, as dcat-ap-hub "
                    f"would run it (exit {completed.returncode}):\n{output[-4000:]}"
                )
            # Only after a successful run: if the build failed, the next check retries it.
            self._built = True
            produced = {name: processed / name for name in expected}
            missing = [name for name, path in produced.items() if not path.is_file()]
            if missing:
                raise ValueError(
                    f"processor.py did not write {_names(missing)} when re-run in isolation."
                )
            digests = {name: _sha256(path) for name, path in produced.items()}
            differing = [
                name for name, path in expected.items() if digests[name] != _sha256(path)
            ]
            if differing:
                raise ValueError(
                    "processor.py does not reproduce the exported "
                    f"{_names(differing)} when re-run in isolation; the published "
                    "dataset would not match its own split."
                )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        requirements = self._project_root / RUNTIME_REQUIREMENTS
        return ProcessorCheckResult(
            checker=self.name,
            sha256=digests,
            runtime=_runtime_summary(requirements),
        )


def _link_tree(source: Path, target: Path, *, skip=frozenset(), overwrite: bool = False) -> None:
    """Mirror ``source`` into ``target`` with hard links (copies across devices)."""
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if relative.parts[0] in skip or path.is_dir():
            continue
        _link_file(path, target / relative, overwrite=overwrite)


def _link_file(source: Path, destination: Path, *, overwrite: bool = False) -> None:
    """Hard-link one file into the dataset view (a copy across devices)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not overwrite:
            raise ValueError(f"Duplicate file in dataset view: {destination.name}")
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _names(names: list[str], limit: int = 10) -> str:
    """Comma-separated names, shortened to ``limit`` plus a count of the rest."""
    shown = ", ".join(names[:limit])
    rest = len(names) - limit
    return f"{shown} and {rest} more" if rest > 0 else shown


def _runtime_summary(requirements: Path) -> str:
    """Describe the processor runtime (image and pinned packages) for provenance."""
    try:
        lines = requirements.read_text(encoding="utf-8").splitlines()
    except OSError:
        return "unknown"
    pins = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    return "debian:trixie-slim python3; " + "; ".join(pins)


def _sha256(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
