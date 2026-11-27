"""Command line interface: ``uv run ade <dataset> [options]``.

``<dataset>`` is an example key (``uv run ade --list``) or a DCAT-AP dataset
URL. Several datasets run one after another; ``--all`` runs every example.
The CLI wires the pipeline together (retriever, harness, metadata generator,
processor check, host validation) and manages the shared MCP server.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .agent.models import (
    DEFAULT_HARNESS,
    DEFAULT_MODEL_BY_PROVIDER,
    DEFAULT_PROVIDER_BY_HARNESS,
    HARNESSES,
    MODELS,
    MODELS_BY_PROVIDER,
    PROVIDERS,
    PROVIDERS_BY_HARNESS,
    resolve_model_config,
)
from .config import PipelineConfig
from .contracts import OUTPUT_FORMATS, CheckError, DatasetSpec
from .host_checks import ALLOWED_TOOLS, DEFAULT_MCP_URL, McpCheckRunner
from .metadata import CroissantBakerMetadataGenerator
from .pipeline import DataEngineeringPipeline
from .processor_check import DockerProcessorChecker
from .retrieval import (
    EXAMPLE_DATASETS,
    DcatApHubRetriever,
    dataset_spec_from_url,
    get_example,
    list_examples,
)


def build_parser() -> argparse.ArgumentParser:
    """Define the command line: datasets first, common options, then advanced tuning."""
    parser = argparse.ArgumentParser(
        prog="ade",
        description=(
            "Prepare DCAT-AP datasets (tabular, image, audio, document, multimodal) "
            "for ML with an agent in a Docker sandbox."
        ),
        epilog="Examples: ade machine-failure | ade bearing --augment | ade https://… --harness pi",
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        metavar="DATASET",
        help="Example key (see --list) or an absolute DCAT-AP dataset URL.",
    )
    parser.add_argument("--all", action="store_true", help="Run every example.")
    parser.add_argument("--list", dest="list_examples", action="store_true", help="List the examples.")
    parser.add_argument(
        "--list-models", action="store_true", help="List providers and models per harness."
    )
    # Old spellings, kept so existing scripts keep working.
    parser.add_argument("--example", action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--url", action="append", default=[], help=argparse.SUPPRESS)
    parser.add_argument("--list-examples", dest="list_examples", action="store_true", help=argparse.SUPPRESS)

    run = parser.add_argument_group("run options")
    run.add_argument(
        "--harness",
        choices=HARNESSES,
        default=DEFAULT_HARNESS,
        help=f"Agent harness (default: {DEFAULT_HARNESS}).",
    )
    run.add_argument(
        "--provider",
        choices=PROVIDERS,
        default=os.getenv("AGENT_MODEL_PROVIDER"),
        help="Model provider (default: $AGENT_MODEL_PROVIDER, else "
        + ", ".join(f"{p} for {h}" for h, p in DEFAULT_PROVIDER_BY_HARNESS.items())
        + ").",
    )
    run.add_argument(
        "--model",
        choices=MODELS,
        metavar="MODEL",
        default=os.getenv("AGENT_MODEL_ID"),
        help="Model ID of the provider (default: $AGENT_MODEL_ID, else the provider default; see --list-models).",
    )
    run.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Let the agent add augmented training data via augment.py (default: off).",
    )
    run.add_argument(
        "--output-format",
        choices=OUTPUT_FORMATS,
        default="csv",
        help="Train/test manifest format (default: csv; dcat-ap-hub reads only csv for now).",
    )
    run.add_argument(
        "--feedback-rounds",
        type=int,
        default=int(os.getenv("ADE_FEEDBACK_ROUNDS", "2")),
        help="How often failing host checks go back to the agent (default: 2).",
    )
    run.add_argument("--force-download", action="store_true", help="Download the dataset again.")
    run.add_argument(
        "--test",
        action="store_true",
        help="Print the composed system prompt, then run normally.",
    )

    advanced = parser.add_argument_group("advanced options")
    advanced.add_argument(
        "--workspace-root",
        type=Path,
        default=Path.cwd(),
        help="Folder holding data/, output/ and prompts/ (default: current directory).",
    )
    advanced.add_argument(
        "--prompt",
        type=Path,
        help="System prompt (default: prompts/skill-based/system.md).",
    )
    advanced.add_argument(
        "--mcp-url",
        default=os.getenv("ADE_MCP_URL", DEFAULT_MCP_URL),
        help="MCP validation server used by the host checks.",
    )
    advanced.add_argument(
        "--no-host-validation",
        action="store_true",
        help="Skip replaying the agent's validator calls (output and processor checks still run).",
    )
    advanced.add_argument("--quiet-download", action="store_true", help="Hide download progress.")
    advanced.add_argument(
        "--opencode-url",
        default=os.getenv("OPENCODE_BASE_URL", "http://127.0.0.1:54321"),
        help="OpenCode server inside the sandbox container.",
    )
    advanced.add_argument(
        "--no-manage-opencode-sandbox",
        action="store_true",
        help="Do not start/stop the OpenCode container (it must already mount the run directory).",
    )
    advanced.add_argument(
        "--opencode-max-continuations",
        type=int,
        default=int(os.getenv("OPENCODE_MAX_CONTINUATIONS", "2")),
        help="Follow-up turns when OpenCode stops with missing outputs.",
    )
    advanced.add_argument(
        "--opencode-provider-retries",
        type=int,
        default=int(os.getenv("OPENCODE_PROVIDER_RETRIES", "2")),
        help="Retries for transient provider errors per OpenCode turn.",
    )
    advanced.add_argument(
        "--opencode-retry-backoff",
        type=float,
        default=float(os.getenv("OPENCODE_RETRY_BACKOFF_SECONDS", "2")),
        help="First OpenCode retry delay in seconds (doubles each retry).",
    )
    advanced.add_argument(
        "--pi-max-continuations",
        type=int,
        default=int(os.getenv("PI_MAX_CONTINUATIONS", "2")),
        help="Follow-up Pi runs when outputs are missing.",
    )
    advanced.add_argument(
        "--pi-provider-retries",
        type=int,
        default=int(os.getenv("PI_PROVIDER_RETRIES", "2")),
        help="Retries for transient provider errors per Pi turn.",
    )
    advanced.add_argument(
        "--pi-retry-backoff",
        type=float,
        default=float(os.getenv("PI_RETRY_BACKOFF_SECONDS", "2")),
        help="First Pi retry delay in seconds.",
    )
    advanced.add_argument(
        "--pi-timeout",
        type=float,
        default=float(os.getenv("PI_TIMEOUT_SECONDS", "1200")),
        help="Timeout in seconds per Pi container run.",
    )
    advanced.add_argument(
        "--pi-stall-timeout",
        type=float,
        default=float(os.getenv("PI_STALL_TIMEOUT_SECONDS", "300")),
        help="Abort and retry when Pi prints nothing for this many seconds.",
    )
    return parser


def _create_harness(
    name: str,
    opencode_url: str,
    *,
    workspace_root: Path,
    max_continuations: int,
    provider_retries: int,
    retry_backoff_seconds: float,
    pi_max_continuations: int,
    pi_provider_retries: int,
    pi_retry_backoff_seconds: float,
    pi_timeout_seconds: float,
    pi_stall_timeout_seconds: float,
    sandbox_manager=None,
):
    """Build the selected agent harness (imported lazily, so Pi needs no OpenCode SDK)."""
    if name == "pi":
        from .agent.pi import PiHarness, PiSettings

        return PiHarness(
            PiSettings(
                project_root=workspace_root,
                timeout_seconds=pi_timeout_seconds,
                stall_timeout_seconds=pi_stall_timeout_seconds,
                max_continuations=pi_max_continuations,
                max_provider_retries=pi_provider_retries,
                retry_backoff_seconds=pi_retry_backoff_seconds,
            )
        )
    if name != "opencode":
        raise ValueError(f"Unknown harness {name!r}")

    from .agent.opencode import OpencodeHarness, OpencodeSettings

    return OpencodeHarness(
        OpencodeSettings(
            base_url=opencode_url,
            max_continuations=max_continuations,
            max_provider_retries=provider_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            require_sandbox_preflight=True,
        ),
        sandbox_manager=sandbox_manager,
    )


def _selected_specs(args, parser: argparse.ArgumentParser) -> tuple[DatasetSpec, ...]:
    """Turn positional datasets (keys or URLs), --all and the old flags into specs."""
    if args.all:
        return tuple(list_examples())
    items = [*args.datasets, *args.example, *args.url]
    if not items:
        parser.error("name a dataset (example key or URL), or use --all / --list")
    specs = []
    for item in items:
        try:
            if item.startswith(("http://", "https://")):
                specs.append(dataset_spec_from_url(item))
            else:
                specs.append(get_example(item))
        except (KeyError, ValueError) as exc:
            parser.error(str(exc.args[0] if exc.args else exc))
    return tuple(specs)


def _print_models() -> None:
    """Print the providers and models each harness supports, marking defaults."""
    for harness, providers in PROVIDERS_BY_HARNESS.items():
        print(f"{harness}:")
        for provider in providers:
            print(f"  {provider}:")
            for model in MODELS_BY_PROVIDER[provider]:
                default = " (default)" if DEFAULT_MODEL_BY_PROVIDER[provider] == model else ""
                print(f"    {model}{default}")


def ensure_mcp_server(workspace_root: Path, runner: McpCheckRunner, *, starter=subprocess.run) -> bool:
    """
    Start the MCP validation server unless it already runs.

    Returns True when this call started it, so the caller stops it again at
    the end. A server that was already running is left alone.
    """
    if runner.available():
        _require_current_tools(runner)
        return False
    print("Starting the MCP validation server (./scripts/mcp start)...", flush=True)
    starter([str(workspace_root / "scripts" / "mcp"), "start"], cwd=workspace_root, check=True)
    if not runner.available():
        raise RuntimeError(f"MCP validation server is still not reachable at {runner.url}.")
    return True


def _require_current_tools(runner: McpCheckRunner) -> None:
    """Fail early when an already running server is older than the tools the host replays."""
    try:
        offered = runner.tool_names()
    except CheckError as exc:
        raise RuntimeError(f"MCP validation server at {runner.url} did not list its tools: {exc}") from exc
    missing = sorted(set(ALLOWED_TOOLS) - offered)
    if missing:
        raise RuntimeError(
            f"The running MCP validation server lacks {', '.join(missing)}; it was "
            "started from an older version. Restart it: ./scripts/mcp stop && ./scripts/mcp start"
        )


def stop_mcp_server(workspace_root: Path, *, stopper=subprocess.run) -> None:
    """Stop the MCP validation server (``./scripts/mcp stop``)."""
    stopper([str(workspace_root / "scripts" / "mcp"), "stop"], cwd=workspace_root, check=False)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``ade``; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_examples:
        for spec in list_examples():
            print(f"{spec.key}: {spec.title}\n  {spec.url}")
        return 0
    if args.list_models:
        _print_models()
        return 0

    specs = _selected_specs(args, parser)
    if args.feedback_rounds < 0:
        parser.error("--feedback-rounds must be 0 or more")
    workspace_root = args.workspace_root.expanduser().resolve()
    try:
        model = resolve_model_config(args.harness, args.provider, args.model)
    except ValueError as exc:
        parser.error(str(exc))

    sandbox_manager = None
    if args.harness == "opencode" and not args.no_manage_opencode_sandbox:
        from .agent.opencode_sandbox import OpencodeSandboxManager

        try:
            sandbox_manager = OpencodeSandboxManager(
                project_root=workspace_root,
                base_url=args.opencode_url,
            )
        except ValueError as exc:
            parser.error(str(exc))

    prompt_path = args.prompt or workspace_root / "prompts" / "skill-based" / "system.md"
    config = PipelineConfig(
        workspace_root=workspace_root,
        prompt_path=prompt_path,
        model=model,
        force_download=args.force_download,
        data_augmentation=args.augment,
        output_format=args.output_format,
        feedback_rounds=args.feedback_rounds,
    )
    try:
        system_prompt = config.load_system_prompt()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if args.test:
        print("\n--- System prompt ---", flush=True)
        print(system_prompt, flush=True)
        print("--- End system prompt ---\n", flush=True)

    # The agents use the MCP tools while working, the host afterwards.
    mcp_runner = McpCheckRunner(args.mcp_url)
    try:
        started_mcp = ensure_mcp_server(workspace_root, mcp_runner)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        parser.error(f"could not start the MCP validation server: {exc}")

    pipeline = DataEngineeringPipeline(
        retriever=DcatApHubRetriever(verbose=not args.quiet_download),
        harness=_create_harness(
            args.harness,
            args.opencode_url,
            workspace_root=workspace_root,
            max_continuations=args.opencode_max_continuations,
            provider_retries=args.opencode_provider_retries,
            retry_backoff_seconds=args.opencode_retry_backoff,
            pi_max_continuations=args.pi_max_continuations,
            pi_provider_retries=args.pi_provider_retries,
            pi_retry_backoff_seconds=args.pi_retry_backoff,
            pi_timeout_seconds=args.pi_timeout,
            pi_stall_timeout_seconds=args.pi_stall_timeout,
            sandbox_manager=sandbox_manager,
        ),
        metadata_generator=CroissantBakerMetadataGenerator(output_format=args.output_format),
        processor_checker=DockerProcessorChecker(workspace_root),
        config=config,
        check_runner=None if args.no_host_validation else mcp_runner,
    )

    failed: list[str] = []
    try:
        for spec in specs:
            try:
                # Download and check the source before starting any agent.
                retrieved = pipeline.prepare(spec)
                result = pipeline.run_spec(spec, prepared=retrieved)
            except ValueError as exc:
                # Pipeline errors are explained in their message; no traceback.
                print(f"{spec.key}: error: {exc}", file=sys.stderr)
                failed.append(spec.key)
                continue
            print(
                f"{result.dataset.spec.key}: harness={result.agent.harness}, "
                f"run={result.agent.run_id}, output={result.agent.output_dir}, "
                f"metadata={result.metadata.path}, "
                f"provenance={result.provenance_path}"
            )
    finally:
        if started_mcp:
            stop_mcp_server(workspace_root)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
