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
    VALIDATION_PLAN_NAME,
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

from dcat_ap_hub import add_processor, ai_ready_record
from dcat_ap_hub.metadata.constants import (
    METADATA_FILENAME,
    SOURCES_MANIFEST,
)
from dcat_ap_hub.metadata.transfer import read_sources_manifest

SOURCE_DATA_DIR_NAME = "data"
SCRATCH_DIR_NAME = "scratch"
DATASET_METADATA_NAME = METADATA_FILENAME
# Per-file hashes and download URLs of the raw data (referenced from provenance).
SOURCE_LISTING_NAME = "source_files.json"
# Directories the skills export model-input and annotation assets into.
SPLIT_ASSET_DIRS = ("train", "test")
# The augmentation library, vendored into augmented dataset packages.
AUGMENT_LIBRARY_DIR = "ade_augment"
VOCAB = "https://data.hammerhai.eu/vocab/"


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

        output_dir = self._create_run_output_dir(spec.key)
        provenance_path = output_dir / "provenance.json"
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
        # only holds what the run adds; its record points at the raw data.
        source_data = self.split_source_listing(
            self.record_source_data(
                retrieved.data_dir,
                record_url=retrieved.spec.url,
                workspace_root=self.config.workspace_root,
            ),
            output_dir,
        )
        source_data["dataset_package"] = package
        source_data["host_validation"] = {
            "check_runner": self.check_runner.name if self.check_runner else None,
            "feedback_rounds": len(rounds) - 1,
            "rounds": rounds,
        }
        self._write_provenance(
            provenance_path,
            retrieved,
            agent_result,
            metadata_result,
            source_data,
            scratch,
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
                output_dir / SOURCE_DATA_DIR_NAME,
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
            "the causes in processor.py (and augment.py), re-export, rerun the "
            f"affected validations, update {AGENT_REPORT_NAME} and "
            f"{VALIDATION_PLAN_NAME}, and finish again only when every check passes."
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
            VALIDATION_PLAN_NAME,
            AUGMENTATION_AUDIT_NAME,
            AUGMENTATION_PREVIEW_NAME,
            AGENT_LOG_NAME,
            AGENT_TRANSCRIPT_NAME,
            SOURCE_DATA_DIR_NAME,
            SCRATCH_DIR_NAME,
            "croissant.json",
            "provenance.json",
            SOURCE_LISTING_NAME,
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
    def split_source_listing(cls, source_data: dict, output_dir: Path) -> dict:
        """
        Move the per-file hashes and URLs to ``source_files.json``.

        Media datasets have thousands of files; provenance keeps counts, the
        distinct download URLs and the hash of the listing instead.
        """
        files, origins = source_data["files"], source_data["origins"]
        listing = {
            name: {"sha256": digest, "origin": origins.get(name)}
            for name, digest in files.items()
        }
        path = output_dir / SOURCE_LISTING_NAME
        path.write_text(json.dumps(listing, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        summary = {key: value for key, value in source_data.items() if key not in ("files", "origins")}
        summary["files"] = {
            "count": len(files),
            "with_origin": len(origins),
            "listing": SOURCE_LISTING_NAME,
            "listing_sha256": cls._sha256(path),
        }
        summary["origin_urls"] = sorted(set(origins.values()))
        return summary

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
        Write the AI-ready package to <output_dir>/data: only the new files.

        Holds a copy of processor.py and a draft dcat-ap-metadata.jsonld for the
        AI-ready dataset, built with dcat-ap-hub from the raw record in
        ``raw_dir``: ``ai_ready_record`` gives it its own id, keeps the raw
        distributions and adds ``prov:wasDerivedFrom`` the raw dataset;
        ``add_processor`` declares the processor. The raw files are not copied:
        a consumer downloads them through the record's distributions. The id and
        processor URL are relative, so they stay valid when published as is.

        With augmentation, augment.py and a copy of the ade_augment library are
        added and declared as ``#augmenter`` and ``#augmentation-library``.
        """
        data_dir = output_dir / SOURCE_DATA_DIR_NAME
        shutil.rmtree(data_dir, ignore_errors=True)
        data_dir.mkdir()
        processor = data_dir / PROCESSOR_FILENAME
        shutil.copy2(output_dir / PROCESSOR_FILENAME, processor)
        metadata_path = data_dir / DATASET_METADATA_NAME
        try:
            document = json.loads((Path(raw_dir) / DATASET_METADATA_NAME).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            document = {}
        try:
            document = ai_ready_record(document, raw_id=spec.url)
        except ValueError:
            # The raw record had no dataset node; derive from the catalog URL.
            raw = {"@graph": [{"@id": spec.url, "@type": "dcat:Dataset", "dct:title": spec.title}]}
            document = ai_ready_record(raw)
        document = add_processor(document)
        package: dict = {
            "processor": {
                "path": f"{SOURCE_DATA_DIR_NAME}/{processor.name}",
                "sha256": cls._sha256(processor),
            },
        }
        if augmentation:
            package["augmenter"], package["augmentation_library"] = cls._package_augmenter(
                output_dir, data_dir
            )
            document = cls._declare_augmenter(document)
        metadata_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        package["metadata"] = {
            "path": f"{SOURCE_DATA_DIR_NAME}/{metadata_path.name}",
            "status": "draft; replaced by the published metadata",
            "sha256": cls._sha256(metadata_path),
        }
        return package

    @classmethod
    def _package_augmenter(cls, output_dir: Path, data_dir: Path) -> tuple[dict, dict]:
        """Copy augment.py and vendor the ade_augment library next to it."""
        augmenter = data_dir / AUGMENT_FILENAME
        shutil.copy2(output_dir / AUGMENT_FILENAME, augmenter)
        library = data_dir / AUGMENT_LIBRARY_DIR
        shutil.rmtree(library, ignore_errors=True)
        shutil.copytree(
            Path(ade_augment.__file__).resolve().parent,
            library,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        files = {
            str(path.relative_to(output_dir)): cls._sha256(path)
            for path in sorted(library.rglob("*"))
            if path.is_file()
        }
        return (
            {"path": f"{SOURCE_DATA_DIR_NAME}/{AUGMENT_FILENAME}", "sha256": cls._sha256(augmenter)},
            {"path": f"{SOURCE_DATA_DIR_NAME}/{AUGMENT_LIBRARY_DIR}", "version": ade_augment.__version__, "files": files},
        )

    @staticmethod
    def _declare_augmenter(document: dict) -> dict:
        """
        Add ``#augmenter`` (augment.py) and ``#augmentation-library`` to the draft.

        Proposed vocabulary, see docs/dcat-ap-hub-interface.md section 6;
        dcat-ap-hub has no ``add_augmenter()`` yet.
        """
        graph = document.get("@graph", [])
        dataset = next(
            (node for node in graph if isinstance(node, dict) and node.get("@id") == "#dataset"),
            None,
        )
        if dataset is None:
            raise ValueError("Draft record has no #dataset node to attach the augmenter to.")
        graph.append({
            "@id": "#augmenter",
            "@type": "rdfs:Resource",
            "dct:title": "Training-data augmentation",
            "dct:description": "augment(split_dir) adds train_augmented and augmentation.csv after process().",
            "dct:conformsTo": {"@id": VOCAB + "Augmenter"},
            "dcat:downloadURL": {"@id": AUGMENT_FILENAME},
            "dct:requires": {"@id": "#augmentation-library"},
        })
        graph.append({
            "@id": "#augmentation-library",
            "@type": "rdfs:Resource",
            "dct:title": "ade_augment",
            "dct:conformsTo": {"@id": VOCAB + "AugmentationLibrary"},
            "dcat:downloadURL": {"@id": AUGMENT_LIBRARY_DIR + "/"},
            "dcat:version": ade_augment.__version__,
        })
        relations = dataset.get("dct:relation", [])
        if not isinstance(relations, list):
            relations = [relations]
        dataset["dct:relation"] = [*relations, {"@id": "#augmenter"}]
        return document

    def _write_provenance(
        self,
        path: Path,
        dataset,
        agent_result,
        metadata_result,
        source_data: dict,
        scratch: list[str] | None = None,
    ) -> None:
        """Write ``provenance.json``: agent identity, artifact hashes, sources, checks, options."""
        model = self.config.model
        agent_identity = {
            "harness": agent_result.harness,
            "provider": model.provider_id,
            "model": model.model_id,
            "run_id": agent_result.run_id,
            "message_id": agent_result.message_id,
        }
        artifacts: dict[str, dict] = {}
        agent_files = (
            PROCESSOR_FILENAME,
            *split_file_names(self.config.output_format),
            AGENT_REPORT_NAME,
            AUGMENT_FILENAME,
            augmented_train_name(self.config.output_format),
            AUGMENTATION_AUDIT_NAME,
            AUGMENTATION_PREVIEW_NAME,
        )
        for name in agent_files:
            artifact_path = path.parent / name
            if not artifact_path.is_file():
                continue  # report and augmentation files are optional
            artifacts[name] = {
                "producer_type": "agent",
                **agent_identity,
                "sha256": self._sha256(artifact_path),
            }

        for role, metadata_key in (
            ("run_log", "run_log"),
            ("run_report", "report"),
        ):
            value = agent_result.metadata.get(metadata_key)
            if not isinstance(value, str):
                continue
            artifact_path = Path(value).expanduser().resolve()
            if not artifact_path.is_file() or artifact_path.parent != path.parent:
                continue
            artifacts[artifact_path.name] = {
                "producer_type": "harness",
                "artifact_role": role,
                **agent_identity,
                "sha256": self._sha256(artifact_path),
            }

        metadata_path = metadata_result.path.expanduser().resolve()
        artifacts[metadata_path.name] = {
            "producer_type": "metadata_generator",
            "generator": metadata_result.generator,
            "derived_from_agent_run": agent_identity,
            "sha256": self._sha256(metadata_path),
        }

        document = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "dataset": {
                "key": dataset.spec.key,
                "title": dataset.spec.title,
                "catalog_url": dataset.spec.url,
            },
            "agent_run": agent_identity,
            "options": {
                "output_format": self.config.output_format,
                "data_augmentation": self.config.data_augmentation,
            },
            "artifacts": artifacts,
            "source_data": source_data,
            # Files the agent left besides its deliverables, kept for diagnosis.
            "scratch": [f"{SCRATCH_DIR_NAME}/{name}" for name in scratch or []],
        }
        temporary_path = path.with_name(f".{path.name}.tmp")
        try:
            temporary_path.write_text(
                json.dumps(document, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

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
