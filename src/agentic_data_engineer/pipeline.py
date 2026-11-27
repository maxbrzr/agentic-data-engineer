"""The harness- and model-neutral pipeline: retrieve → agent → host checks → package → metadata.

See :class:`DataEngineeringPipeline`. Everything outside the agent runs on
the host; generated code only ever runs in Docker containers.
"""

import ast
import hashlib
import json
import re
import shutil
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import ade_augment

from .augment_check import check_augment_script
from .report_check import check_report
from .provenance import PROVENANCE_NAME, build_provenance, run_files, write_provenance
from .publication import build_dataset_record
from .augmentation_output import (
    AUGMENTATION_PREVIEW_NAME,
    augmentation_audit_error,
)
from .config import PipelineConfig
from .host_checks import run_host_checks
from .sandbox_paths import to_sandbox
from .contracts import (
    AGENT_LOG_NAME,
    AGENT_REPORT_NAME,
    AGENT_TRANSCRIPT_NAME,
    AUGMENT_FILENAME,
    AUGMENTATION_AUDIT_NAME,
    PROCESSOR_FILENAME,
    CheckRunner,
    AgentHarness,
    AgentRequest,
    DatasetMetadataGenerator,
    DatasetRetriever,
    DatasetSpec,
    PipelineRunResult,
    ProcessorChecker,
    RetrievedDataset,
    augmented_train_name,
    split_file_names,
)
from .retrieval import get_example, list_examples

from dcat_ap_hub.metadata.constants import (
    METADATA_FILENAME,
    SOURCES_MANIFEST,
)
from dcat_ap_hub.metadata.transfer import read_sources_manifest

SCRATCH_DIR_NAME = "scratch"
DATASET_METADATA_NAME = METADATA_FILENAME
# Directories the skills export model-input and annotation assets into.
SPLIT_ASSET_DIRS = ("train", "test")
# The augmentation library, vendored into augmented dataset packages.
AUGMENT_LIBRARY_DIR = "ade_augment"


class DataEngineeringPipeline:
    """Harness- and model-neutral orchestration for retrieval and processing."""

    def __init__(
        self,
        *,
        retriever: DatasetRetriever,
        harness: AgentHarness,
        metadata_generator: DatasetMetadataGenerator,
        processor_checker: ProcessorChecker,
        config: PipelineConfig,
        check_runner: CheckRunner | None = None,
    ) -> None:
        """Wire the pipeline's ports; ``check_runner=None`` skips replaying the agent's validator calls."""
        self.retriever = retriever
        self.harness = harness
        self.metadata_generator = metadata_generator
        self.processor_checker = processor_checker
        self.config = config
        # Replays the agent's validation tools after the run; None skips that
        # part (the output, augment.py and processor checks still run).
        self.check_runner = check_runner

    def run(self, example_key: str, *, force_download: bool | None = None) -> PipelineRunResult:
        """Run the pipeline for a configured example key."""
        return self.run_spec(
            get_example(example_key),
            force_download=force_download,
        )

    def prepare(
        self,
        spec: DatasetSpec,
        *,
        force_download: bool | None = None,
    ) -> RetrievedDataset:
        """
        Retrieve a dataset and check it before any agent starts.

        Raises ``ValueError`` when the source cannot be used, e.g. when its
        metadata lacks what Croissant generation needs (such as a license).
        """
        retrieved = self.retriever.retrieve(
            spec,
            self.config.data_root,
            force=self.config.force_download if force_download is None else force_download,
        )
        self.metadata_generator.preflight(retrieved)
        return retrieved

    def run_spec(
        self,
        spec: DatasetSpec,
        *,
        force_download: bool | None = None,
        prepared: RetrievedDataset | None = None,
    ) -> PipelineRunResult:
        """Run the pipeline for a configured example or URL-derived spec."""
        retrieved = prepared or self.prepare(spec, force_download=force_download)

        started = datetime.now(UTC).isoformat(timespec="seconds")
        output_dir = self._create_run_output_dir(spec.key)
        provenance_path = output_dir / PROVENANCE_NAME
        provenance_path.unlink(missing_ok=True)
        output_format = self.config.output_format
        workspace = self.config.workspace_root
        sandbox_data = to_sandbox(retrieved.data_dir, workspace)
        sandbox_output = to_sandbox(output_dir, workspace)
        request = AgentRequest(
            dataset=retrieved,
            output_dir=output_dir,
            system_prompt=self.config.load_system_prompt(),
            data_augmentation=self.config.data_augmentation,
            output_format=output_format,
            sandbox_data_dir=sandbox_data,
            sandbox_output_dir=sandbox_output,
            task_prompt=self._build_task_prompt(
                sandbox_data,
                sandbox_output,
                guidance=self.config.load_example_guidance(spec.key),
                output_format=output_format,
            ),
        )
        try:
            agent_result, package, rounds = self._run_agent_with_feedback(request)
        finally:
            # Agent containers live only as long as the run (OpenCode server).
            close = getattr(self.harness, "close", None)
            if close is not None:
                close(request)
        scratch = self.move_scratch_files(output_dir, output_format=output_format)
        metadata_result = self.metadata_generator.generate(retrieved, output_dir)
        # The raw files are recorded where they are, not copied: the package
        # only holds what the run adds; its record points at the raw dataset.
        source_data = self.record_source_data(
            retrieved.data_dir,
            record_url=retrieved.spec.url,
            workspace_root=self.config.workspace_root,
        )
        ended = datetime.now(UTC).isoformat(timespec="seconds")
        raw_uri = self.write_dataset_record(
            output_dir,
            retrieved,
            augmentation=self.config.data_augmentation,
            activity=self._activity_summary(agent_result, rounds, started, ended),
        )
        self._write_provenance(
            provenance_path,
            raw_uri=raw_uri,
            started=started,
            ended=ended,
            agent_result=agent_result,
            metadata_generator=metadata_result.generator,
            source_data=source_data,
            details={
                "options": {
                    "output_format": output_format,
                    "data_augmentation": self.config.data_augmentation,
                },
                "host_validation": {
                    "check_runner": self.check_runner.name if self.check_runner else None,
                    "feedback_rounds": len(rounds) - 1,
                    "rounds": rounds,
                },
                "dataset_package": package,
                "raw_data": {
                    key: source_data[key]
                    for key in ("path", "record_url", "sources_manifest", "unrecorded", "failed_sources")
                },
                # Files the agent left besides its deliverables, kept for diagnosis.
                "scratch": [f"{SCRATCH_DIR_NAME}/{name}" for name in scratch],
            },
        )
        return PipelineRunResult(
            dataset=retrieved,
            agent=agent_result,
            metadata=metadata_result,
            provenance_path=provenance_path,
        )

    def run_examples(
        self,
        example_keys: Iterable[str] | None = None,
        *,
        force_download: bool | None = None,
    ) -> tuple[PipelineRunResult, ...]:
        """Run several examples (all by default) one after another."""
        keys = (
            tuple(example_keys)
            if example_keys is not None
            else tuple(spec.key for spec in list_examples())
        )
        return tuple(
            self.run(key, force_download=force_download)
            for key in keys
        )

    def _run_agent_with_feedback(self, request: AgentRequest) -> tuple[Any, dict, list[dict]]:
        """
        Run the agent, then verify on the host and hand failures back.

        After the agent reports completion, :meth:`_host_checks` runs every
        check again. Failures are sent into the same agent session via
        ``harness.resume`` up to ``config.feedback_rounds`` times; after that
        the run fails. Returns (final agent result, dataset package
        description, one record per round for provenance).
        """
        agent_result = self.harness.run(request, self.config.model)
        rounds: list[dict] = []
        rounds_allowed = self.config.feedback_rounds
        for round_index in range(rounds_allowed + 1):
            problems, record, package = self._host_checks(request, agent_result)
            rounds.append({"round": round_index, "run_id": agent_result.run_id, **record, "problems": problems})
            if not problems:
                return agent_result, package, rounds
            if round_index == rounds_allowed:
                raise ValueError(
                    f"Agent run {agent_result.run_id!r} still fails host checks after "
                    f"{rounds_allowed} feedback round(s): " + " | ".join(problems)
                )
            agent_result = self.harness.resume(
                request,
                self.config.model,
                agent_result,
                self._feedback_prompt(problems, request.agent_output_dir),
            )
        raise AssertionError("unreachable")

    def _host_checks(self, request: AgentRequest, agent_result) -> tuple[list[str], dict, dict | None]:
        """
        Everything the host verifies after the agent says it is done.

        Order: required outputs and static checks; the agent's declared
        validator calls replayed through the check runner; then (only if all
        passed) packaging and the isolated processor check. Returns
        (problems, record for provenance, package description).
        """
        output_dir = request.output_dir
        output_format = self.config.output_format
        augmentation = self.config.data_augmentation
        record: dict = {}
        problems = self._agent_output_problems(
            output_dir,
            data_augmentation=augmentation,
            required_outputs=request.required_outputs,
        )
        if self.check_runner is not None:
            check_problems, checks = run_host_checks(
                self.check_runner,
                output_dir,
                augmentation=augmentation,
                tool_calls=agent_result.tool_calls,
                tool_run_dir=request.agent_output_dir,
            )
            problems += check_problems
            record["checks"] = checks
        if problems:
            return problems, record, None

        retrieved = request.dataset
        package = self.build_dataset_package(
            output_dir, retrieved.spec, retrieved.data_dir, augmentation=augmentation
        )
        # process() (and augment()) must reproduce the exports byte for byte.
        expected = list(split_file_names(output_format))
        if augmentation:
            # The audit holds the hash of every augmented asset.
            expected += [augmented_train_name(output_format), AUGMENTATION_AUDIT_NAME]
        manifests = sorted(expected)
        # Every exported asset too (copied files, derived series files and
        # augmented files), so nothing below train/ or test/ escapes the check.
        expected += _split_assets(output_dir)
        try:
            check = self.processor_checker.check(
                self.package_files(output_dir, augmentation=augmentation),
                {name: output_dir / name for name in expected},
                raw_dir=retrieved.data_dir,
            )
        except ValueError as exc:
            record["processor_check"] = {"ok": False, "problem": str(exc)}
            return [f"processor check: {exc}"], record, None
        package["processor_check"] = {
            "checker": check.checker,
            "reproduced": manifests,
            "assets_reproduced": len(check.sha256) - len(manifests),
            "runtime": check.runtime,
        }
        record["processor_check"] = {"ok": True}
        return [], record, package

    @staticmethod
    def _feedback_prompt(problems: list[str], output_dir: Path) -> str:
        """Message sent back into the agent session when host checks fail."""
        listed = "\n".join(f"- {problem}" for problem in problems)
        return (
            "You reported completion, but the host re-ran the checks on "
            f"{output_dir} and found these problems:\n{listed}\n\n"
            "Resume from the work already done; do not restart exploration. Fix "
            "the causes in processor.py (and augment.py), re-export, call the "
            f"affected validators again, update {AGENT_REPORT_NAME}, and finish "
            "again only when every check passes."
        )

    @staticmethod
    def _build_task_prompt(
        data_dir, output_dir, *, guidance: str = "", output_format: str = "csv"
    ) -> str:
        """Per-run task prompt: data and output paths, expected artifacts, optional guidance."""
        train_name, test_name = split_file_names(output_format)
        prompt = (
            "Follow the system instructions completely. "
            f"The read-only local dataset is in {data_dir}. "
            f"Write every generated artifact to {output_dir}. "
            f"Analyze the dataset, create the reusable processor at {output_dir}/{PROCESSOR_FILENAME}, "
            "run every validation required by the system instructions and the loaded "
            f"skill, and export validated train/test splits as {train_name} and {test_name}. "
            "The pipeline generates and validates croissant.json after your run; "
            f"do not create or edit that file. Do not report success unless {PROCESSOR_FILENAME}, "
            f"{train_name}, and {test_name} exist, process() in {PROCESSOR_FILENAME} "
            "reproduces them, and every applicable validation passes."
        )
        if guidance.strip():
            prompt += "\n\nDataset-specific guidance:\n" + guidance.strip()
        return prompt

    def _create_run_output_dir(self, example_key: str) -> Path:
        """Create a unique ``output/<key>/runs/<time>__<provider>__<model>__<id>`` folder."""
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        provider = self._path_component(self.config.model.provider_id)
        model = self._path_component(self.config.model.model_id)
        run_name = f"{timestamp}__{provider}__{model}__{uuid4().hex[:8]}"
        output_dir = self.config.output_root / example_key / "runs" / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir

    @staticmethod
    def _path_component(value: str) -> str:
        """Make a provider or model ID safe as a folder name component."""
        component = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
        return (component or "unnamed")[:80]

    @staticmethod
    def _require_agent_outputs(
        output_dir,
        run_id: str,
        *,
        data_augmentation: bool = False,
        required_outputs: tuple[str, ...] = (PROCESSOR_FILENAME, "train.csv", "test.csv"),
    ) -> None:
        """Reject harness completion unless required artifacts reached the host."""
        problems = DataEngineeringPipeline._agent_output_problems(
            output_dir, data_augmentation=data_augmentation, required_outputs=required_outputs
        )
        if problems:
            raise ValueError(f"Agent run {run_id!r}: " + "; ".join(problems))

    @staticmethod
    def _agent_output_problems(
        output_dir,
        *,
        data_augmentation: bool = False,
        required_outputs: tuple[str, ...] = (PROCESSOR_FILENAME, "train.csv", "test.csv"),
    ) -> list[str]:
        """Problems with the agent's outputs: missing files, a skeletal report, no ``process()``, invalid ``augment.py``."""
        missing = [
            name
            for name in required_outputs
            if not (output_dir / name).is_file()
        ]
        if missing:
            return [f"required host artifacts are missing from {output_dir}: {missing}"]
        problems = check_report(output_dir / AGENT_REPORT_NAME, augmentation=data_augmentation)
        if not DataEngineeringPipeline._defines_process(output_dir / PROCESSOR_FILENAME):
            problems.append(
                "processor.py does not define the module-level process(data_dir, "
                "output_dir) function required by dcat-ap-hub"
            )
        if data_augmentation:
            error = augmentation_audit_error(output_dir)
            if error:
                problems.append(f"augmentation is enabled, but {error}")
            script_problems = check_augment_script(output_dir / AUGMENT_FILENAME)
            if script_problems:
                problems.append(
                    f"{AUGMENT_FILENAME} may only use the ade_augment library: "
                    + "; ".join(script_problems)
                )
        return problems

    @staticmethod
    def _defines_process(processor_path: Path) -> bool:
        """Check statically (without executing agent code) for process()."""
        try:
            tree = ast.parse(processor_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            return False
        return any(
            isinstance(node, ast.FunctionDef)
            and node.name == "process"
            and len(node.args.args) == 2
            for node in tree.body
        )

    @staticmethod
    def move_scratch_files(output_dir: Path, *, output_format: str = "csv") -> list[str]:
        """
        Move files the agent left besides its deliverables into ``scratch/``.

        A run's top level then holds only declared artifacts; hidden harness
        state (``.pi-sessions`` …) stays where it is. Returns the moved names.
        """
        declared = {
            PROCESSOR_FILENAME,
            AUGMENT_FILENAME,
            *split_file_names(output_format),
            augmented_train_name(output_format),
            *SPLIT_ASSET_DIRS,
            AGENT_REPORT_NAME,
            AUGMENTATION_AUDIT_NAME,
            AUGMENTATION_PREVIEW_NAME,
            AGENT_LOG_NAME,
            AGENT_TRANSCRIPT_NAME,
            SCRATCH_DIR_NAME,
            DATASET_METADATA_NAME,
            AUGMENT_LIBRARY_DIR,
            "croissant.json",
            PROVENANCE_NAME,
        }
        moved = sorted(
            path.name
            for path in output_dir.iterdir()
            if path.name not in declared and not path.name.startswith(".")
        )
        if moved:
            (output_dir / SCRATCH_DIR_NAME).mkdir(exist_ok=True)
            for name in moved:
                shutil.move(str(output_dir / name), str(output_dir / SCRATCH_DIR_NAME / name))
        return moved

    @classmethod
    def record_source_data(
        cls,
        data_dir: Path,
        *,
        record_url: str | None = None,
        workspace_root: Path | None = None,
    ) -> dict:
        """
        Record the raw dataset in place (no copy): a hash per file and its origin.

        Besides a hash per file, this records the catalog record and, from the
        hub's sources manifest, the URL every file was downloaded from. Files
        the manifest does not account for (placed by hand, or a folder not
        downloaded by the hub) are listed as ``unrecorded``; downloads that
        failed or returned an HTML page as ``failed_sources``.
        """
        target = Path(data_dir).resolve()
        files = {
            str(file.relative_to(target)): cls._sha256(file)
            for file in sorted(target.rglob("*"))
            if file.is_file()
        }
        manifest = read_sources_manifest(target)
        sidecars = {DATASET_METADATA_NAME, SOURCES_MANIFEST}
        origins: dict[str, str] = {}
        failed: list[dict] = []
        if manifest is not None:
            sources = manifest.get("sources", [])
            for name, entry in manifest.get("files", {}).items():
                source = sources[entry["source"]]
                if name in files and entry.get("sha256") == files[name]:
                    origins[name] = source["url"]
            failed = [
                {key: source.get(key) for key in ("title", "url", "status", "error") if source.get(key)}
                for source in sources
                if source.get("status") != "downloaded"
            ]
        try:
            location = str(target.relative_to(workspace_root.resolve())) if workspace_root else str(target)
        except ValueError:
            location = str(target)
        return {
            "path": location,
            "record_url": record_url,
            "sources_manifest": SOURCES_MANIFEST if manifest is not None else None,
            "files": files,
            "origins": origins,
            "unrecorded": sorted(name for name in files if name not in origins and name not in sidecars),
            "failed_sources": failed,
        }

    @classmethod
    def build_dataset_package(
        cls,
        output_dir: Path,
        spec: DatasetSpec,
        raw_dir: Path,
        *,
        augmentation: bool = False,
    ) -> dict:
        """
        Prepare the package files at the run folder's top level; returns their hashes.

        The package is what a consumer puts next to the raw files: processor.py
        and, with augmentation, augment.py and a vendored copy of the
        ade_augment library (``ade_augment/``, written here). The raw files are
        not copied: a consumer downloads them through the raw dataset the record
        points to. The record itself is written at the end of the run
        (:meth:`write_dataset_record`). ``spec`` and ``raw_dir`` are accepted for
        symmetry with the record.
        """
        package: dict = {
            "processor": {
                "path": PROCESSOR_FILENAME,
                "sha256": cls._sha256(output_dir / PROCESSOR_FILENAME),
            },
        }
        library = output_dir / AUGMENT_LIBRARY_DIR
        shutil.rmtree(library, ignore_errors=True)
        if augmentation:
            package["augmenter"], package["augmentation_library"] = cls._package_augmenter(output_dir)
        return package

    @staticmethod
    def package_files(output_dir: Path, *, augmentation: bool = False) -> dict[str, Path]:
        """Names and run-folder paths of the package files (what goes next to the raw files)."""
        files = {PROCESSOR_FILENAME: output_dir / PROCESSOR_FILENAME}
        if augmentation:
            files[AUGMENT_FILENAME] = output_dir / AUGMENT_FILENAME
            files[AUGMENT_LIBRARY_DIR] = output_dir / AUGMENT_LIBRARY_DIR
        return files

    @classmethod
    def write_dataset_record(
        cls,
        output_dir: Path,
        retrieved: RetrievedDataset,
        *,
        augmentation: bool = False,
        activity: dict | None = None,
    ) -> str:
        """
        Write ``dcat-ap-metadata.jsonld`` for the AI-ready dataset; returns the raw dataset URI.

        Built from the raw record next to the raw data (see
        :mod:`agentic_data_engineer.publication`). Package files that exist are
        declared; ``croissant.json``, ``provenance.jsonld`` and ``report.md``
        are declared whenever they are part of the run (provenance is written
        right after the record).
        """
        try:
            raw_document = json.loads(
                (Path(retrieved.data_dir) / DATASET_METADATA_NAME).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            raw_document = {}
        now = datetime.now(UTC).isoformat(timespec="seconds")
        activity = {
            "started": now,
            "ended": now,
            "software_version": _software_version(),
            "harness": "",
            "model": "",
            "description": "",
            **(activity or {}),
        }
        files = {PROCESSOR_FILENAME: output_dir / PROCESSOR_FILENAME}
        if augmentation and (output_dir / AUGMENT_FILENAME).is_file():
            files[AUGMENT_FILENAME] = output_dir / AUGMENT_FILENAME
            files[f"{AUGMENT_LIBRARY_DIR}/"] = output_dir / AUGMENT_LIBRARY_DIR
            activity.setdefault("augmentation_library_version", ade_augment.__version__)
        for name in ("croissant.json", AGENT_REPORT_NAME):
            if (output_dir / name).is_file():
                files[name] = output_dir / name
        files[PROVENANCE_NAME] = output_dir / PROVENANCE_NAME
        document = build_dataset_record(
            raw_document,
            raw_uri=retrieved.spec.url,
            raw_title=retrieved.metadata_title or retrieved.spec.title,
            files=files,
            activity=activity,
            issued=now[:10],
        )
        metadata_path = output_dir / DATASET_METADATA_NAME
        metadata_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return next(
            node["dct:source"]["@id"] for node in document["@graph"] if "dct:source" in node
        )

    def _activity_summary(self, agent_result, rounds: list[dict], started: str, ended: str) -> dict:
        """The short account of the run that goes into the record's activity."""
        model = self.config.model
        checks = (
            f"host checks passed after {len(rounds) - 1} feedback round(s)"
            if self.check_runner is not None
            else "host validator replay was disabled"
        )
        return {
            "started": started,
            "ended": ended,
            "software_version": _software_version(),
            "harness": agent_result.harness,
            "model": f"{model.provider_id}/{model.model_id}",
            "description": (
                f"An LLM agent ({model.provider_id}/{model.model_id}, {agent_result.harness} "
                f"harness, Docker sandbox) wrote processor.py; {checks}, and process() "
                "reproduced every export byte for byte in an isolated container."
            ),
        }

    @classmethod
    def _package_augmenter(cls, output_dir: Path) -> tuple[dict, dict]:
        """Vendor the ade_augment library next to augment.py; returns both descriptions."""
        library = output_dir / AUGMENT_LIBRARY_DIR
        shutil.copytree(
            Path(ade_augment.__file__).resolve().parent,
            library,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        files = {
            path.relative_to(output_dir).as_posix(): cls._sha256(path)
            for path in sorted(library.rglob("*"))
            if path.is_file()
        }
        return (
            {"path": AUGMENT_FILENAME, "sha256": cls._sha256(output_dir / AUGMENT_FILENAME)},
            {"path": AUGMENT_LIBRARY_DIR, "version": ade_augment.__version__, "files": files},
        )

    def _write_provenance(
        self,
        path: Path,
        *,
        raw_uri: str,
        started: str,
        ended: str,
        agent_result,
        metadata_generator: str,
        source_data: dict,
        details: dict,
    ) -> None:
        """Write ``provenance.jsonld`` (PROV-O, see :mod:`agentic_data_engineer.provenance`)."""
        model = self.config.model
        output_format = self.config.output_format
        deliverables = (
            PROCESSOR_FILENAME,
            *split_file_names(output_format),
            AGENT_REPORT_NAME,
            AUGMENT_FILENAME,
            augmented_train_name(output_format),
            AUGMENTATION_AUDIT_NAME,
            AUGMENTATION_PREVIEW_NAME,
        )
        files = run_files(
            path.parent,
            deliverables,
            logs=(AGENT_LOG_NAME, AGENT_TRANSCRIPT_NAME),
            metadata=("croissant.json",),
            host=(DATASET_METADATA_NAME, AUGMENT_LIBRARY_DIR),
        )
        document = build_provenance(
            output_dir=path.parent,
            raw_uri=raw_uri,
            started=started,
            ended=ended,
            software_version=_software_version(),
            agent={
                "harness": agent_result.harness,
                "provider": model.provider_id,
                "model": model.model_id,
                "run_id": agent_result.run_id,
                "message_id": agent_result.message_id,
            },
            files=files,
            source_data=source_data,
            activity_details=details,
            metadata_generator=metadata_generator,
            processor_checker=getattr(self.processor_checker, "name", None),
        )
        write_provenance(path, document)

    @staticmethod
    def _sha256(path: Path) -> str:
        """SHA-256 of a file, read in chunks."""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def _split_assets(output_dir: Path) -> list[str]:
    """Run-relative POSIX paths of every file below ``train/`` and ``test/``."""
    return sorted(
        path.relative_to(output_dir).as_posix()
        for split in ("train", "test")
        if (output_dir / split).is_dir()
        for path in (output_dir / split).rglob("*")
        if path.is_file()
    )


def _software_version() -> str:
    """Installed version of agentic-data-engineer."""
    try:
        from importlib.metadata import version

        return version("agentic-data-engineer")
    except Exception:  # not installed as a distribution (e.g. plain checkout)
        return "unknown"
