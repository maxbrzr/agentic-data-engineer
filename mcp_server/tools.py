"""Tool registration for the MCP server.

Tools receive paths that the agent knows from its own container. The data and
output folders are mounted at the same ``/workspace`` paths here, so a path can
be used unchanged; every path is checked to stay inside the allowed root.
"""

import hashlib
import json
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
    """Read a manifest; in CSV only truly empty fields count as missing."""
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
    """Read ``augmentation.csv`` as text; raise when missing or empty."""
    path = root / AUGMENTATION_AUDIT
    if not path.is_file():
        raise ValueError(f"{AUGMENTATION_AUDIT} is missing.")
    audit = pd.read_csv(path, dtype=str, keep_default_na=False)
    if audit.empty:
        raise ValueError(f"{AUGMENTATION_AUDIT} has no audit entries.")
    return audit


# Schema written by ade_augment (see docs/dcat-ap-hub-interface.md, section 3).
AUDIT_COLUMNS = [
    "row_index", "parent_row_indices", "technique", "call", "variant", "seed",
    "parameters", "file_name", "parent_file_names", "parent_sha256", "sha256",
]


def _require_audit_columns(audit: pd.DataFrame, columns: list[str]) -> None:
    """Raise unless the audit has all ``columns``."""
    missing = [column for column in columns if column not in audit.columns]
    if missing:
        raise ValueError(f"{AUGMENTATION_AUDIT} is missing columns: {missing}.")


def _file_sha256(root: Path, relative_path: str) -> str:
    """SHA-256 of a file inside the run directory (paths outside are rejected)."""
    path = (root / relative_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Referenced file is not a file inside the run directory: {relative_path!r}.")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_sha256(values) -> str:
    """ade_augment's row hash for CSV rows read as text."""
    text = json.dumps([str(value) for value in values], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _augmented_train_path(root: Path, fmt: str) -> Path:
    """Path of ``train_augmented.<fmt>``; raise when it is missing."""
    path = root / f"train_augmented.{fmt}"
    if not path.is_file():
        raise ValueError(f"{path.name} is missing; run augment(output_dir) first.")
    if root not in path.resolve().parents:
        raise ValueError(f"{path.name} points outside the run directory.")
    return path


def _audit_lineage(audit: pd.DataFrame, original_rows: int) -> dict[int, list[int]]:
    """Map variant row indices to parent row indices and check the index ranges."""
    parents: dict[int, list[int]] = {}
    for entry in audit.to_dict("records"):
        variant = int(entry["row_index"])
        if variant in parents:
            raise ValueError(f"row_index {variant} appears more than once.")
        indices = [int(index) for index in json.loads(entry["parent_row_indices"])]
        if not indices or any(not 0 <= index < original_rows for index in indices):
            raise ValueError(f"Variant row {variant} has parents outside the original training rows.")
        parents[variant] = indices
    return parents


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
    def validate_series(
        run_dir: str,
        time_col: str,
        file_column: str = "series_file_name",
        exclude_from_numeric: list[str] | None = None,
        min_length: int = 2,
    ) -> dict:
        """Check per-observation time-series files referenced by the manifests.

        For manifests with one row per observation whose time series live in
        <split>/series/ (multimodal skill). file_column holds one path or an
        ordered list of paths (one per stream) per row. Checks safe paths in
        the manifest format, one row per file, exact directory coverage,
        readable files with at least min_length rows, identical columns per
        stream across files, a strictly increasing time_col, numeric and finite
        channels (except exclude_from_numeric), no empty cells, and no
        byte-identical series files within or across splits. Returns ok,
        problems (the first failure) and, on success, file counts, columns and
        the min/median/max series length. Values are not compared with the
        source data; check that yourself.
        """
        root = _resolve_run_dir(run_dir)
        _find_split_files(root)
        try:
            summary = validation.test_series_validation(
                root, time_col, file_column=file_column,
                exclude_from_numeric=exclude_from_numeric, min_length=min_length,
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"ok": False, "problems": [str(exc)]}
        return {"ok": True, "problems": [], **summary}

    @mcp.tool()
    def validate_augmentation(
        run_dir: str,
        modality: str,
        target_columns: list[str],
        multi_label_columns: list[str] | None = None,
        file_column: str | None = None,
    ) -> dict:
        """Check augment()'s output against the canonical training split.

        Call after running augment(output_dir). modality: "image", "audio" or
        "tabular". target_columns: every target augmentation must preserve,
        including alternative targets. file_column defaults to
        "<modality>_file_name". Compares train.<fmt> (baseline) with
        train_augmented.<fmt> and augmentation.csv (written by ade_augment):
        preserves_originals (same columns, original rows unchanged and first;
        CSV: byte-identical prefix), audit_coverage (one audit row per added
        row), lineage (parents are original rows; file and row hashes match;
        variants live under train/augmented/), targets (variants keep every
        parent's targets) and, for images, pixels (variants differ from their
        parents and from sibling variants). Returns ok, checked, not_checked
        and problems.
        """
        root = _resolve_run_dir(run_dir)
        fmt, train_path, _ = _find_split_files(root)
        modality = modality.strip().lower()
        if modality not in AUGMENTATION_MODALITIES:
            raise ToolError(f"modality must be one of {AUGMENTATION_MODALITIES}.")

        checked, not_checked, problems = [], [], []

        def run(name, check):
            """Run one named check and record its problem instead of stopping."""
            checked.append(name)
            try:
                check()
            except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
                problems.append(f"{name}: {exc}")

        try:
            augmented_path = _augmented_train_path(root, fmt)
            train = validation._read_manifest(train_path)
            augmented = validation._read_manifest(augmented_path)
            audit = _read_audit(root)
            _require_audit_columns(audit, AUDIT_COLUMNS)
            originals = len(train)
            parents = _audit_lineage(audit, originals)
        except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
            problems.append(str(exc))
            return {"ok": False, "checked": checked, "not_checked": not_checked, "problems": problems}

        def preserves_originals():
            """Original rows come first and unchanged (CSV: byte-identical prefix)."""
            if list(train.columns) != list(augmented.columns):
                raise ValueError("train_augmented has different columns than train.")
            if len(augmented) <= originals:
                raise ValueError("train_augmented adds no rows.")
            if fmt == "csv":
                if not augmented_path.read_bytes().startswith(train_path.read_bytes()):
                    raise ValueError("train_augmented.csv does not start with train.csv byte for byte.")
            else:
                pd.testing.assert_frame_equal(
                    train.reset_index(drop=True),
                    augmented.iloc[:originals].reset_index(drop=True),
                    check_exact=True,
                )

        def audit_coverage():
            """Exactly one audit row per added row."""
            expected = set(range(originals, len(augmented)))
            if set(parents) != expected:
                missing = sorted(expected - set(parents))[:10]
                unexpected = sorted(set(parents) - expected)[:10]
                raise ValueError(f"audit rows do not match added rows; missing {missing}, unexpected {unexpected}.")

        column = file_column or f"{modality}_file_name"
        file_parents: dict[str, list[str]] = {}

        def lineage():
            """Parents are original rows and every recorded hash matches the files/rows."""
            records = audit.to_dict("records")
            if modality == "tabular":
                if fmt != "csv":
                    not_checked.append("row hashes (Parquet)")
                    return
                text_train = pd.read_csv(train_path, dtype=str, keep_default_na=False, na_filter=False)
                text_augmented = pd.read_csv(augmented_path, dtype=str, keep_default_na=False, na_filter=False)
                for entry in records:
                    variant = int(entry["row_index"])
                    expected = [_row_sha256(text_train.iloc[p].tolist()) for p in parents[variant]]
                    if json.loads(entry["parent_sha256"]) != expected:
                        raise ValueError(f"parent hash mismatch for row {variant}.")
                    if entry["sha256"] != _row_sha256(text_augmented.iloc[variant].tolist()):
                        raise ValueError(f"row hash mismatch for row {variant}.")
                return
            if column not in augmented.columns:
                raise ValueError(f"train_augmented has no column {column!r}.")
            for entry in records:
                variant = int(entry["row_index"])
                name = entry["file_name"]
                if str(augmented.iloc[variant][column]) != name:
                    raise ValueError(f"row {variant} does not reference its audited file {name!r}.")
                if not name.startswith("train/augmented/"):
                    raise ValueError(f"variant {name!r} is not under train/augmented/.")
                parent_names = json.loads(entry["parent_file_names"])
                expected_names = [str(train.iloc[p][column]) for p in parents[variant]]
                if parent_names != expected_names:
                    raise ValueError(f"parent files of {name!r} do not match its parent rows.")
                if json.loads(entry["parent_sha256"]) != [_file_sha256(root, n) for n in parent_names]:
                    raise ValueError(f"parent hash mismatch for {name!r}.")
                if entry["sha256"] != _file_sha256(root, name):
                    raise ValueError(f"file hash mismatch for {name!r}.")
                file_parents[name] = parent_names

        run("preserves_originals", preserves_originals)
        run("audit_coverage", audit_coverage)
        run("lineage", lineage)
        original_train = augmented.iloc[:originals]
        run("targets", lambda: validation.test_augmentation_targets(
            original_train, augmented, parents, target_columns,
            multi_label_columns=multi_label_columns or [],
        ))
        if modality == "image":
            run("pixels", lambda: validation.test_image_augmentation_pixels(root, file_parents))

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
