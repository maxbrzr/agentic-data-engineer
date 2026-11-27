"""Harness- and backend-neutral data types and ports (Protocols) of the pipeline.

The pipeline depends only on these: retrievers, agent harnesses, metadata
generators, processor checkers and check runners are swappable adapters.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# Fixed names for the agent session record in every run directory.
AGENT_LOG_NAME = "agent.log"
AGENT_TRANSCRIPT_NAME = "agent_transcript.md"

# The agent's reusable processor; dcat-ap-hub calls its module-level
# process(data_dir, output_dir). Same name as dcat_ap_hub's PROCESSOR_FILENAME.
PROCESSOR_FILENAME = "processor.py"
# Written by the agent (skill-based prompt) next to the processor.
AGENT_REPORT_NAME = "report.md"
# Only with --augment: augment(split_dir), built from ade_augment.
AUGMENT_FILENAME = "augment.py"
AUGMENTATION_AUDIT_NAME = "augmentation.csv"
# The agent's declaration of the validator calls the host replays after the run.

OUTPUT_FORMATS = ("csv", "parquet")


def split_file_names(output_format: str) -> tuple[str, str]:
    """Return the train/test manifest file names for an output format."""
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output format {output_format!r}; choose one of {OUTPUT_FORMATS}."
        )
    return f"train.{output_format}", f"test.{output_format}"


def augmented_train_name(output_format: str) -> str:
    """The augmented training manifest written by augment()."""
    split_file_names(output_format)
    return f"train_augmented.{output_format}"


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """A dataset that the current pipeline is allowed to process."""

    key: str
    title: str
    url: str
    local_dir_name: str | None = None
    metadata_resource: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievedDataset:
    """Local result of retrieving one dataset."""

    spec: DatasetSpec
    data_dir: Path
    metadata_title: str
    files: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Harness-neutral model selection."""

    provider_id: str
    model_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AgentRequest:
    """Harness-neutral request for one data-engineering run."""

    dataset: RetrievedDataset
    output_dir: Path
    system_prompt: str
    task_prompt: str
    data_augmentation: bool = False
    output_format: str = "csv"
    # Container paths (/workspace/...) the agent sees; None in tests that run
    # without a sandbox, where the host paths are used.
    sandbox_data_dir: str | None = None
    sandbox_output_dir: str | None = None

    @property
    def agent_data_dir(self) -> str:
        """Dataset folder as the agent sees it."""
        return self.sandbox_data_dir or str(self.dataset.data_dir)

    @property
    def agent_output_dir(self) -> str:
        """Run folder as the agent and the MCP tools see it."""
        return self.sandbox_output_dir or str(self.output_dir)

    @property
    def required_outputs(self) -> tuple[str, ...]:
        """Artifacts that must exist before the host accepts the run."""
        outputs = (PROCESSOR_FILENAME, *split_file_names(self.output_format))
        if self.data_augmentation:
            outputs += (
                AUGMENT_FILENAME,
                augmented_train_name(self.output_format),
                AUGMENTATION_AUDIT_NAME,
            )
        return outputs


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Normalized result returned by any agent harness."""

    harness: str
    run_id: str
    output_dir: Path
    message_id: str | None = None
    artifacts: tuple[Path, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Every tool call of the session in order, as {"tool": harness tool name,
    # "arguments": {...}}; the host replays the validator calls among them.
    tool_calls: tuple[Mapping[str, Any], ...] = ()


@runtime_checkable
class DatasetRetriever(Protocol):
    """Port implemented by retrieval backends such as DCAT-AP Hub."""

    def retrieve(
        self,
        spec: DatasetSpec,
        destination_root: Path,
        *,
        force: bool = False,
    ) -> RetrievedDataset:
        """Download (or reuse) the dataset below ``destination_root`` and describe it."""
        ...


@runtime_checkable
class AgentHarness(Protocol):
    """Port implemented by OpenCode, Pi, or another agent harness."""

    @property
    def name(self) -> str:
        """Harness name recorded in provenance."""
        ...

    def run(self, request: AgentRequest, model: ModelConfig) -> AgentRunResult:
        """Run the agent on the request until the required outputs exist."""
        ...

    def resume(
        self,
        request: AgentRequest,
        model: ModelConfig,
        previous: AgentRunResult,
        message: str,
    ) -> AgentRunResult:
        """Continue the same session with ``message`` (host feedback)."""
        ...

    def close(self, request: AgentRequest) -> None:
        """Release what the run needed (e.g. stop the agent container)."""
        ...


@runtime_checkable
class CheckRunner(Protocol):
    """Port that runs one validation tool (the MCP tools the agent also uses)."""

    @property
    def name(self) -> str:
        """Identifies the runner in provenance (e.g. the MCP URL)."""
        ...

    def call(self, tool: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the tool result (``ok``, ``problems``, ...); raise ``CheckError`` on tool errors."""
        ...


class CheckError(RuntimeError):
    """A validation tool could not run (bad arguments, unreachable server, ...)."""


@dataclass(frozen=True, slots=True)
class MetadataGenerationResult:
    """Normalized result returned by a dataset metadata generator."""

    generator: str
    path: Path


@runtime_checkable
class DatasetMetadataGenerator(Protocol):
    """Port implemented by Croissant Baker or another metadata backend."""

    @property
    def name(self) -> str:
        """Generator name recorded in provenance."""
        ...

    def preflight(self, dataset: RetrievedDataset) -> None:
        """Validate source-side prerequisites before the agent runs."""
        ...

    def generate(
        self,
        dataset: RetrievedDataset,
        output_dir: Path,
    ) -> MetadataGenerationResult:
        """Write the metadata file for the agent's outputs and return its path."""
        ...


@dataclass(frozen=True, slots=True)
class ProcessorCheckResult:
    """Outcome of re-running a packaged dataset folder's processor."""

    checker: str
    sha256: Mapping[str, str]
    runtime: str


@runtime_checkable
class ProcessorChecker(Protocol):
    """Port that re-runs processor.py on the raw files plus the package files, isolated from the host."""

    @property
    def name(self) -> str:
        """Checker name recorded in provenance."""
        ...

    def check(
        self,
        package_files: Mapping[str, Path],
        expected: Mapping[str, Path],
        *,
        raw_dir: Path | None = None,
    ) -> ProcessorCheckResult:
        """
        Run the processor on raw_dir + package files; raise unless every expected file is reproduced.

        ``package_files`` maps names in the dataset folder (``processor.py``,
        ``augment.py``, ``ade_augment``) to files or folders in the run folder.
        """
        ...


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    """Complete result of retrieval, agent processing, and metadata generation."""

    dataset: RetrievedDataset
    agent: AgentRunResult
    metadata: MetadataGenerationResult
    provenance_path: Path
