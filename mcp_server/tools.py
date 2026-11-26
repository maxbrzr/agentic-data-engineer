"""Tool registration for the MCP server.

Tools receive paths that the agent knows from its own container. The data and
output folders are mounted at the same absolute paths here, so a path can be
used unchanged; every path is checked to stay inside the allowed root.
"""

import ast
import hashlib
import logging
import os
from pathlib import Path

import pandas as pd
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import validation

logger = logging.getLogger(__name__)

SPLIT_FORMATS = ("csv", "parquet")


def _resolve_run_dir(run_dir: str) -> Path:
    """Return the run directory if it exists below MCP_OUTPUT_ROOT, else raise ToolError."""
    root_value = os.environ.get("MCP_OUTPUT_ROOT")
    if not root_value:
        raise ToolError("The MCP server has no MCP_OUTPUT_ROOT configured.")
    output_root = Path(root_value).resolve()
    try:
        path = Path(run_dir).resolve(strict=True)
    except OSError as exc:
        raise ToolError(f"Run directory does not exist: {run_dir}") from exc
    if output_root not in path.parents or not path.is_dir():
        raise ToolError(f"run_dir must be a directory inside {output_root}: {run_dir}")
    return path


def _find_split_files(run_dir: Path) -> tuple[str, Path, Path]:
    """Return (format, train path, test path) for exactly one manifest format."""
    found = [
        fmt
        for fmt in SPLIT_FORMATS
        if (run_dir / f"train.{fmt}").is_file() or (run_dir / f"test.{fmt}").is_file()
    ]
    if len(found) != 1:
        raise ToolError(
            "Expected train/test manifests in exactly one format "
            f"({', '.join(SPLIT_FORMATS)}); found: {found or 'none'}."
        )
    fmt = found[0]
    train, test = run_dir / f"train.{fmt}", run_dir / f"test.{fmt}"
    for path in (train, test):
        if not path.is_file():
            raise ToolError(f"Missing manifest: {path.name}")
        # Reject symlinks that point outside the run directory.
        if run_dir not in path.resolve().parents:
            raise ToolError(f"Manifest points outside the run directory: {path.name}")
    return fmt, train, test


def _read_split(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        # Only truly empty fields are missing; strings such as "NA" stay values.
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    return pd.read_parquet(path)


def _empty_cells(df: pd.DataFrame) -> dict[str, int]:
    """Count empty cells per column: null/NaN or a blank string."""
    counts = {}
    for column in df.columns:
        series = df[column]
        blank = series.map(lambda value: isinstance(value, str) and not value.strip())
        count = int((series.isna() | blank).sum())
        if count:
            counts[str(column)] = count
    return counts


AUGMENTATION_AUDIT = "augmentation.csv"
AUGMENTATION_MODALITIES = ("image", "audio", "tabular")


def _read_audit(root: Path) -> pd.DataFrame:
    path = root / AUGMENTATION_AUDIT
    if not path.is_file():
        raise ValueError(f"{AUGMENTATION_AUDIT} is missing.")
    audit = pd.read_csv(path, dtype=str, keep_default_na=False)
    if audit.empty:
        raise ValueError(f"{AUGMENTATION_AUDIT} has no audit entries.")
    return audit


def _require_audit_columns(audit: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in audit.columns]
    if missing:
        raise ValueError(f"{AUGMENTATION_AUDIT} is missing columns: {missing}.")


def _file_sha256(root: Path, relative_path: str) -> str:
    path = (root / relative_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Referenced file is not a file inside the run directory: {relative_path!r}.")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_augmentation_inputs(root: Path, train: pd.DataFrame, file_column: str, audit: pd.DataFrame):
    """Build lineage/target inputs for file-based audits (one row per variant file)."""
    _require_audit_columns(audit, ["file_name", "original_file_name", "original_sha256", "augmented_sha256"])
    if file_column not in train.columns:
        raise ValueError(f"Training manifest has no column {file_column!r}.")
    paths = train[file_column]
    if not all(isinstance(path, str) and path for path in paths):
        raise ValueError(f"{file_column!r} must contain scalar paths; lists of paths are not supported.")
    if paths.duplicated().any():
        raise ValueError(f"{file_column!r} contains duplicate paths.")
    if audit["file_name"].duplicated().any():
        raise ValueError(f"{AUGMENTATION_AUDIT} must have exactly one row per variant file.")

    has_partner = "partner_file_name" in audit.columns
    parent_keys, parent_hashes, result_hashes = {}, {}, {}
    for row in audit.to_dict("records"):
        parents, hashes = [row["original_file_name"]], [row["original_sha256"]]
        partner = row.get("partner_file_name", "").strip() if has_partner else ""
        if partner:
            parents.append(partner)
            hashes.append(row.get("partner_sha256", ""))
        parent_keys[row["file_name"]] = parents
        parent_hashes[row["file_name"]] = hashes
        result_hashes[row["file_name"]] = row["augmented_sha256"]

    variants = set(parent_keys)
    exported_hashes = {path: _file_sha256(root, path) for path in paths}
    original_hashes = {path: digest for path, digest in exported_hashes.items() if path not in variants}
    augmented_train = train.set_index(file_column, drop=False)
    original_train = augmented_train.loc[[path for path in augmented_train.index if path not in variants]]
    return parent_keys, parent_hashes, result_hashes, original_hashes, exported_hashes, original_train, augmented_train


def _tabular_parent_keys(audit: pd.DataFrame) -> dict[int, list[int]]:
    """Map final train row indices of variants to their parent row indices."""
    _require_audit_columns(audit, ["row_index", "original_row_index"])
    parent_keys = {}
    for row in audit.to_dict("records"):
        variant = int(row["row_index"])
        if variant in parent_keys:
            raise ValueError(f"{AUGMENTATION_AUDIT} lists row_index {variant} more than once.")
        parents = [int(row["original_row_index"])]
        if row.get("parameters", "").strip():
            pairs = ast.literal_eval(row["parameters"])
            named = {pair[0]: pair[1] for pair in pairs if isinstance(pair, (list, tuple)) and len(pair) == 2}
            if "parent_row_indices" in named:
                parents = [int(index) for index in named["parent_row_indices"]]
        parent_keys[variant] = parents
    return parent_keys


def register_tools(mcp: MCPServer) -> None:
    """Register all tools on the server."""

    @mcp.tool()
    def validate_tabular(
        run_dir: str,
        target_col: str,
        task_type: str,
        exclude_from_numeric: list[str] | None = None,
        key_columns: list[str] | None = None,
        group_columns: list[str] | None = None,
        time_col: str | None = None,
        require_chronological: bool = False,
        expected_freq: str | None = None,
        expected_timezone: str | None = None,
    ) -> dict:
        """Run the existing tabular split checks on exported CSV/Parquet files.

        Supply the split-driving target, classification/regression task, observation
        keys and protected groups. Every column must be numeric, except those in
        exclude_from_numeric (key, timestamp, file-reference columns); no column
        may contain empty cells or infinite values.
        Temporal checks require time_col and require_chronological=True.
        For regular time-indexed splits, expected_freq additionally checks the
        time column as a DatetimeIndex, including expected_timezone (None: naive).
        Returns ok and problems; the existing suite stops at its first failure.
        This does not execute processor.py or check parser determinism.
        """
        root = _resolve_run_dir(run_dir)
        _, train_path, test_path = _find_split_files(root)
        try:
            train = validation._read_manifest(train_path)
            test = validation._read_manifest(test_path)
            validation.test_tabular_splits(
                train, test,
                target_col, task_type=task_type,
                exclude_from_numeric=exclude_from_numeric,
                key_columns=key_columns, group_columns=group_columns,
                time_col=time_col, require_chronological=require_chronological,
            )
            # The suite skips excluded columns for infinity; check every column.
            for frame in (train, test):
                validation.test_no_infinite_values(frame)
            if expected_freq is not None:
                if time_col is None:
                    raise ValueError("expected_freq requires time_col.")
                for frame in (train, test):
                    indexed = frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame[time_col])))
                    validation.test_datetimeindex_consistency(indexed, expected_timezone)
                    validation.test_timestamps(indexed, expected_freq)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"ok": False, "problems": [str(exc)]}
        return {"ok": True, "problems": []}

    @mcp.tool()
    def validate_image(
        run_dir: str,
        target_col: str | None = None,
        multi_label: bool = False,
        list_columns: list[str] | None = None,
        file_column: str = "image_file_name",
        allow_repeated_files: bool = False,
    ) -> dict:
        """Run existing image manifest, file, coverage and duplicate checks.

        File references must be scalar paths. list_columns describes annotation
        lists, not lists of file paths. allow_repeated_files permits a shared
        recording image within one split. Cross-split content checks always run.
        Structured annotations and source-copy equality need separate checks.
        This is not the augmentation audit suite. Returns the first failure.
        """
        root = _resolve_run_dir(run_dir)
        _find_split_files(root)
        try:
            validation.test_image_validation(
                root, target_col, multi_label=multi_label, list_columns=list_columns,
                file_column=file_column, allow_repeated_files=allow_repeated_files,
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"ok": False, "problems": [str(exc)]}
        return {"ok": True, "problems": []}

    @mcp.tool()
    def validate_audio(
        run_dir: str,
        target_col: str | None = None,
        multi_label: bool = False,
        list_columns: list[str] | None = None,
        file_column: str = "audio_file_name",
    ) -> dict:
        """Run existing waveform manifest, file, coverage and duplicate checks.

        Requires scalar audio paths; Mel arrays and lists of file paths are not
        supported by this suite. Checks signatures and WAV structure, not full
        decoding of every codec. Cross-split content checks always run.
        Structured annotations and source-copy equality need separate checks.
        This is not the augmentation audit suite. Returns the first failure.
        """
        root = _resolve_run_dir(run_dir)
        _find_split_files(root)
        try:
            validation.test_audio_validation(
                root, target_col, multi_label=multi_label,
                list_columns=list_columns, file_column=file_column,
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"ok": False, "problems": [str(exc)]}
        return {"ok": True, "problems": []}

    @mcp.tool()
    def validate_augmentation(
        run_dir: str,
        modality: str,
        target_columns: list[str],
        multi_label_columns: list[str] | None = None,
        file_column: str | None = None,
    ) -> dict:
        """Run the augmentation checks that need no pre-augmentation baseline.

        modality: "image", "audio" or "tabular". target_columns: every target
        that augmentation must preserve, including alternative targets.
        file_column defaults to "image_file_name" / "audio_file_name".
        Reads the final train manifest and augmentation.csv of run_dir.
        Runs: lineage (image/audio: audited parent and result hashes against the
        exported files), targets (variants keep their parents' targets) and, for
        images, pixels (variants differ from parents and from sibling variants).
        Not run: preservation of originals and audit completeness (need a
        baseline); for tabular also lineage (row hashes use an agent-defined
        serialization). Report these as not validated. Returns ok, checked,
        not_checked and problems.
        """
        root = _resolve_run_dir(run_dir)
        _, train_path, _ = _find_split_files(root)
        modality = modality.strip().lower()
        if modality not in AUGMENTATION_MODALITIES:
            raise ToolError(f"modality must be one of {AUGMENTATION_MODALITIES}.")

        not_checked = ["preserves_originals (needs baseline)", "audit_coverage (needs baseline)"]
        checked, problems = [], []

        def run(name, check):
            checked.append(name)
            try:
                check()
            except (ValueError, TypeError, KeyError, OSError) as exc:
                problems.append(f"{name}: {exc}")

        try:
            train = validation._read_manifest(train_path)
            audit = _read_audit(root)
            multi_label = multi_label_columns or []
            if modality == "tabular":
                not_checked.append("lineage (row hashes use an agent-defined serialization)")
                parent_keys = _tabular_parent_keys(audit)
                augmented_train = train.reset_index(drop=True)
                original_train = augmented_train.drop(
                    index=[key for key in parent_keys if key in augmented_train.index]
                )
            else:
                column = file_column or f"{modality}_file_name"
                (parent_keys, parent_hashes, result_hashes, original_hashes,
                 exported_hashes, original_train, augmented_train) = _file_augmentation_inputs(
                    root, train, column, audit,
                )
                run("lineage", lambda: validation.test_augmentation_lineage(
                    parent_keys, parent_hashes, result_hashes, original_hashes, exported_hashes,
                ))
                if modality == "image":
                    run("pixels", lambda: validation.test_image_augmentation_pixels(root, parent_keys))
            run("targets", lambda: validation.test_augmentation_targets(
                original_train, augmented_train, parent_keys, target_columns,
                multi_label_columns=multi_label,
            ))
        except (ValueError, TypeError, KeyError, OSError, SyntaxError) as exc:
            problems.append(str(exc))

        result = {
            "ok": not problems,
            "checked": checked,
            "not_checked": not_checked,
            "problems": problems,
        }
        logger.info(
            "validate_augmentation %s (%s): ok=%s, problems=%d",
            root, modality, result["ok"], len(problems),
        )
        return result

    @mcp.tool()
    def check_split_manifests(run_dir: str) -> dict:
        """Check the exported train/test manifests of a run directory.

        Pass your output directory (the run directory containing train/test).
        Checks that train and test exist in one format (CSV or Parquet), are
        non-empty, have identical columns in identical order and contain no
        empty cells (null, NaN or blank strings). Returns `ok`, the row counts,
        the columns, empty-cell counts per split and column, and a list of
        `problems`; fix every problem and call the tool again.
        """
        root = _resolve_run_dir(run_dir)
        fmt, train_path, test_path = _find_split_files(root)
        try:
            train, test = _read_split(train_path), _read_split(test_path)
        except Exception as exc:  # unreadable file: report, do not crash the server
            raise ToolError(f"Cannot read manifests: {exc}") from exc

        problems = []
        for name, df in (("train", train), ("test", test)):
            if df.empty:
                problems.append(f"{name}.{fmt} has no rows.")
            duplicates = sorted({str(c) for c in df.columns if list(df.columns).count(c) > 1})
            if duplicates:
                problems.append(f"{name}.{fmt} has duplicate column names: {duplicates}.")
        if list(train.columns) != list(test.columns):
            problems.append(
                "train and test columns differ (names or order): "
                f"train={list(map(str, train.columns))}, test={list(map(str, test.columns))}."
            )
        empty = {"train": _empty_cells(train), "test": _empty_cells(test)}
        for name, counts in empty.items():
            if counts:
                problems.append(f"{name}.{fmt} has empty cells: {counts}.")

        result = {
            "ok": not problems,
            "format": fmt,
            "train_rows": len(train),
            "test_rows": len(test),
            "columns": [str(c) for c in train.columns],
            "empty_cells": empty,
            "problems": problems,
        }
        logger.info(
            "check_split_manifests %s: ok=%s, problems=%d", root, result["ok"], len(problems)
        )
        return result
