"""Dataset validators owned by the MCP server; no generated code is executed here."""

import ast
import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

OUTPUT_FORMATS = ("csv", "parquet")

SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}


# DataFrame validation


def _require_dataframe(df: pd.DataFrame, name: str) -> None:
    """Raise unless the value is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame, got {type(df).__name__}.")


def _require_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    dataframe_name: str,
) -> None:
    """Raise when any of ``columns`` is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{dataframe_name} is missing required columns: {missing}.")


def test_non_empty(df: pd.DataFrame, dataframe_name: str = "DataFrame") -> None:
    """Require at least one row and one column."""
    _require_dataframe(df, dataframe_name)
    if df.empty or len(df.columns) == 0:
        raise ValueError(
            f"{dataframe_name} must contain at least one row and one column."
        )


def test_unique_columns(df: pd.DataFrame, dataframe_name: str = "DataFrame") -> None:
    """Require unique column names."""
    _require_dataframe(df, dataframe_name)
    duplicates = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicates:
        raise ValueError(
            f"{dataframe_name} contains duplicate column names: {duplicates}."
        )


def test_numeric_columns(
    df: pd.DataFrame,
    exclude_columns: Sequence[str] | None = None,
) -> None:
    """Require model columns to be numeric or boolean."""
    _require_dataframe(df, "DataFrame")
    excluded = set(exclude_columns or ())
    unknown_exclusions = sorted(excluded - set(df.columns))
    if unknown_exclusions:
        raise ValueError(
            f"Excluded columns are not present in the DataFrame: {unknown_exclusions}."
        )

    non_numeric = [
        column
        for column in df.columns
        if column not in excluded
        and not (is_numeric_dtype(df[column].dtype) or is_bool_dtype(df[column].dtype))
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric model columns found: {non_numeric}.")


def test_no_missing_values(df: pd.DataFrame) -> None:
    """Require every value to be present."""
    _require_dataframe(df, "DataFrame")
    missing_counts = df.isna().sum()
    missing = {
        str(column): int(count) for column, count in missing_counts.items() if count > 0
    }
    if missing:
        raise ValueError(f"Missing values found: {missing}.")


def test_no_infinite_values(
    df: pd.DataFrame,
    exclude_columns: Sequence[str] | None = None,
) -> None:
    """Reject positive and negative infinity in numeric model columns."""
    _require_dataframe(df, "DataFrame")
    excluded = set(exclude_columns or ())
    infinite_counts: dict[str, int] = {}

    for column in df.columns:
        if column in excluded or not is_numeric_dtype(df[column].dtype):
            continue
        count = int(np.isinf(df[column].to_numpy(dtype=float, na_value=np.nan)).sum())
        if count:
            infinite_counts[str(column)] = count

    if infinite_counts:
        raise ValueError(f"Infinite values found: {infinite_counts}.")


def test_target_column(
    df: pd.DataFrame,
    target_col: str,
    *,
    require_non_constant: bool = True,
    dataframe_name: str = "DataFrame",
) -> None:
    """Require complete targets without blank strings, optionally non-constant."""
    _require_dataframe(df, dataframe_name)
    _require_columns(df, [target_col], dataframe_name=dataframe_name)

    target = df[target_col]
    if target.isna().any():
        raise ValueError(
            f"Target column {target_col!r} contains missing values in {dataframe_name}."
        )
    if any(isinstance(value, str) and not value.strip() for value in target):
        raise ValueError(
            f"Target column {target_col!r} contains blank labels in {dataframe_name}."
        )
    # Native list cells (Parquet) are compared as tuples, since lists are unhashable.
    comparable = target.map(
        lambda value: tuple(value) if isinstance(value, (list, np.ndarray)) else value
    )
    if require_non_constant and comparable.nunique(dropna=False) < 2:
        raise ValueError(
            f"Target column {target_col!r} is constant in {dataframe_name}."
        )


def test_timestamps(df: pd.DataFrame, expected_freq: str | pd.Timedelta) -> None:
    """Require a sorted, unique DatetimeIndex with one exact interval."""
    _require_dataframe(df, "DataFrame")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Timestamp validation requires a pandas DatetimeIndex.")
    if len(df.index) < 2:
        raise ValueError(
            "At least two timestamps are required to validate a frequency."
        )
    if not df.index.is_monotonic_increasing:
        raise ValueError("DatetimeIndex must be sorted in increasing order.")
    if not df.index.is_unique:
        raise ValueError("DatetimeIndex contains duplicate timestamps.")

    try:
        expected = pd.Timedelta(expected_freq)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid expected frequency {expected_freq!r}.") from exc
    if expected <= pd.Timedelta(0):
        raise ValueError("Expected frequency must be greater than zero.")

    time_diffs = df.index.to_series().diff().dropna()
    mismatches = int((time_diffs != expected).sum())
    if mismatches:
        observed = sorted({str(value) for value in time_diffs.unique()})
        raise ValueError(
            f"Timestamp frequency mismatch in {mismatches} interval(s); "
            f"expected {expected}, observed {observed[:10]}."
        )


def test_datetimeindex_consistency(
    df: pd.DataFrame,
    expected_timezone: str | None = None,
) -> None:
    """Require a DatetimeIndex with the expected timezone convention."""
    _require_dataframe(df, "DataFrame")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Expected a pandas DatetimeIndex.")

    actual_timezone = None if df.index.tz is None else str(df.index.tz)
    if actual_timezone != expected_timezone:
        raise ValueError(
            f"DatetimeIndex timezone is {actual_timezone!r}; "
            f"expected {expected_timezone!r}."
        )


def _cell_list(value: object, split_name: str, row_index: object, column: str) -> list:
    """Return a list cell: a Python list literal (CSV) or a native list (Parquet)."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if not isinstance(value, str):
        raise ValueError(
            f"{split_name} row {row_index} must encode {column!r} as "
            "a Python list literal or a native list."
        )
    try:
        items = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(
            f"{split_name} row {row_index} contains an invalid list "
            f"literal in {column!r}: {value!r}."
        ) from exc
    if not isinstance(items, list):
        raise ValueError(
            f"{split_name} row {row_index} must contain a list in {column!r}."
        )
    return items


def _test_inline_list_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    list_columns: Sequence[str] | None,
) -> None:
    """Require each selected cell to contain a list (literal in CSV, native in Parquet)."""
    columns = list(list_columns or ())
    if not columns:
        return

    for split_name, split_df in (("Training split", train_df), ("Test split", test_df)):
        _require_columns(split_df, columns, dataframe_name=split_name)
        for column in columns:
            for row_index, value in split_df[column].items():
                _cell_list(value, split_name, row_index, column)


# Split and leakage validation

def test_split_schema(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Require identical ordered columns and dtypes in both splits."""
    test_non_empty(train_df, "Training split")
    test_non_empty(test_df, "Test split")
    test_unique_columns(train_df, "Training split")
    test_unique_columns(test_df, "Test split")

    train_columns = list(train_df.columns)
    test_columns = list(test_df.columns)
    if train_columns != test_columns:
        raise ValueError(
            "Train/test columns differ in names or order: "
            f"train={train_columns}, test={test_columns}."
        )

    mismatched_dtypes = {
        column: (str(train_df[column].dtype), str(test_df[column].dtype))
        for column in train_columns
        if train_df[column].dtype != test_df[column].dtype
    }
    if mismatched_dtypes:
        raise ValueError(f"Train/test dtypes differ: {mismatched_dtypes}.")


def _row_hashes(df: pd.DataFrame, columns: Sequence[str]) -> pd.Index:
    """Unique hashes of the rows over ``columns``."""
    _require_columns(df, columns, dataframe_name="DataFrame")
    return pd.Index(pd.util.hash_pandas_object(df[list(columns)], index=False).unique())


def test_no_shared_rows(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    key_columns: Sequence[str] | None = None,
) -> None:
    """Reject observations with the same key in both splits."""
    test_split_schema(train_df, test_df)
    columns = list(key_columns) if key_columns is not None else list(train_df.columns)
    if not columns:
        raise ValueError(
            "At least one key column is required for cross-split row checks."
        )

    shared = _row_hashes(train_df, columns).intersection(_row_hashes(test_df, columns))
    if len(shared):
        raise ValueError(
            f"Found {len(shared)} shared observation key(s) across train and test "
            f"using columns {columns}."
        )


def test_no_group_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_columns: Sequence[str],
) -> None:
    """Require every protected group to occur in only one split."""
    columns = list(group_columns)
    if not columns:
        raise ValueError(
            "At least one group column is required for group-leakage validation."
        )

    train_groups = _row_hashes(train_df, columns)
    test_groups = _row_hashes(test_df, columns)
    overlap = train_groups.intersection(test_groups)
    if len(overlap):
        raise ValueError(
            f"Found {len(overlap)} protected group(s) in both splits "
            f"using columns {columns}."
        )


def _datetime_values(
    df: pd.DataFrame, time_col: str | None, split_name: str
) -> pd.Series:
    """Timestamps of a split, from ``time_col`` or a DatetimeIndex."""
    if time_col is None:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(
                f"{split_name} must use a DatetimeIndex when no time column is supplied."
            )
        values = pd.Series(df.index, index=df.index)
    else:
        _require_columns(df, [time_col], dataframe_name=split_name)
        values = pd.to_datetime(df[time_col], errors="coerce", utc=True)

    if values.isna().any():
        raise ValueError(f"{split_name} contains invalid or missing timestamps.")
    return values


def test_chronological_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_col: str | None = None,
) -> None:
    """Require all training observations to precede all test observations."""
    train_time = _datetime_values(train_df, time_col, "Training split")
    test_time = _datetime_values(test_df, time_col, "Test split")
    if train_time.max() >= test_time.min():
        raise ValueError(
            "Chronological leakage detected: the latest training timestamp must be "
            "strictly earlier than the earliest test timestamp."
        )


def test_classification_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    *,
    require_contiguous_integers: bool = True,
) -> None:
    """Validate classification label coverage and optional integer encoding."""
    test_target_column(train_df, target_col, dataframe_name="Training split")
    test_target_column(
        test_df,
        target_col,
        require_non_constant=False,
        dataframe_name="Test split",
    )

    train_labels = set(train_df[target_col].unique().tolist())
    test_labels = set(test_df[target_col].unique().tolist())
    unseen = test_labels - train_labels
    if unseen:
        raise ValueError(
            f"Test split contains labels not present in training: {sorted(unseen)}."
        )

    if require_contiguous_integers:
        target = train_df[target_col]
        if not is_integer_dtype(target.dtype) or is_bool_dtype(target.dtype):
            raise ValueError("Classification labels must use an integer dtype.")
        expected = set(range(len(train_labels)))
        if train_labels != expected:
            raise ValueError(
                f"Classification labels must be contiguous integers starting at 0; "
                f"found {sorted(train_labels)}."
            )


def test_tabular_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    *,
    task_type: str,
    exclude_from_numeric: Sequence[str] | None = None,
    key_columns: Sequence[str] | None = None,
    group_columns: Sequence[str] | None = None,
    time_col: str | None = None,
    require_chronological: bool = False,
) -> None:
    """Run the generic gatekeeper suite for final tabular train/test outputs."""
    normalized_task = task_type.strip().lower()
    if normalized_task not in {"classification", "regression"}:
        raise ValueError("task_type must be either 'classification' or 'regression'.")
    if target_col in set(exclude_from_numeric or ()):
        raise ValueError(
            "The target column cannot be excluded from numeric validation."
        )

    test_split_schema(train_df, test_df)
    for split_name, split_df in (("Training split", train_df), ("Test split", test_df)):
        test_no_missing_values(split_df)
        test_no_infinite_values(split_df, exclude_from_numeric)
        test_numeric_columns(split_df, exclude_from_numeric)
        test_target_column(
            split_df,
            target_col,
            require_non_constant=split_name == "Training split",
            dataframe_name=split_name,
        )

    test_no_shared_rows(train_df, test_df, key_columns)
    if group_columns is not None:
        test_no_group_leakage(train_df, test_df, group_columns)
    if require_chronological:
        test_chronological_split(train_df, test_df, time_col)
    if normalized_task == "classification":
        test_classification_labels(train_df, test_df, target_col)


# Image validation

def test_image_manifests(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str | None = None,
    *,
    multi_label: bool = False,
    file_column: str = "file_name",
    allow_repeated_files: bool = False,
) -> None:
    """Check manifest schemas and keys, plus optional classification targets.

    ``allow_repeated_files`` permits several rows of one split to reference the
    same file (e.g. one recording-level image repeated over time points).
    """
    test_split_schema(train_df, test_df)
    for split_name, manifest in (("train", train_df), ("test", test_df)):
        _require_columns(manifest, [file_column], dataframe_name=split_name)
        paths = manifest[file_column]
        if paths.isna().any():
            raise ValueError(f"{split_name} contains missing {file_column} values.")
        if not allow_repeated_files and paths.duplicated().any():
            raise ValueError(f"{split_name} contains duplicate {file_column} values.")

    shared_paths = set(train_df[file_column]) & set(test_df[file_column])
    if shared_paths:
        raise ValueError(f"Train and test reference the same {file_column} values.")

    if target_col is None:
        return

    test_target_column(
        train_df, target_col, require_non_constant=multi_label,
        dataframe_name="Training split",
    )
    test_target_column(
        test_df,
        target_col,
        require_non_constant=False,
        dataframe_name="Test split",
    )

    if not multi_label:
        return
    else:
        def parse_label_lists(
            series: pd.Series, split_name: str
        ) -> tuple[set[str | int], type]:
            """Parse multi-label cells of one split and check a single element type."""
            observed: set[str | int] = set()
            element_type: type | None = None
            for row_index, value in series.items():
                labels = _cell_list(value, split_name, row_index, target_col)
                labels = [
                    label.item() if isinstance(label, np.generic) else label
                    for label in labels
                ]
                if not labels:
                    raise ValueError(
                        f"{split_name} row {row_index} must contain a non-empty "
                        f"label list in {target_col!r}."
                    )
                row_types = {type(label) for label in labels}
                if len(row_types) != 1 or next(iter(row_types)) not in {str, int}:
                    raise ValueError(
                        f"{split_name} row {row_index} must contain only strings or "
                        f"only integers in {target_col!r}: {labels}."
                    )
                row_type = next(iter(row_types))
                if element_type is None:
                    element_type = row_type
                elif element_type is not row_type:
                    raise ValueError(
                        f"{split_name} mixes string and integer label lists in "
                        f"{target_col!r}."
                    )
                if row_type is str and any(not label.strip() for label in labels):
                    raise ValueError(
                        f"{split_name} row {row_index} contains a blank label in "
                        f"{target_col!r}."
                    )
                if len(labels) != len(set(labels)):
                    raise ValueError(
                        f"{split_name} row {row_index} contains duplicate labels in "
                        f"{target_col!r}: {labels}."
                    )
                if labels != sorted(labels):
                    raise ValueError(
                        f"{split_name} row {row_index} must sort labels "
                        f"deterministically in {target_col!r}: {labels}."
                    )
                observed.update(labels)
            assert element_type is not None
            return observed, element_type

        train_targets, train_type = parse_label_lists(
            train_df[target_col], "Training split"
        )
        test_targets, test_type = parse_label_lists(test_df[target_col], "Test split")
        if train_type is not test_type:
            raise ValueError(
                f"Train/test {target_col!r} list element types differ: "
                f"train={train_type.__name__}, test={test_type.__name__}."
            )

    unseen_targets = test_targets - train_targets
    if unseen_targets:
        raise ValueError(
            f"Test split contains {target_col!r} values not present in training: "
            f"{sorted(map(str, unseen_targets))}."
        )


def _resolve_image_path(
    output_dir: Path,
    file_name: object,
    split_name: str,
    *,
    folder: str = "images",
    kind: str = "image",
) -> Path:
    """Resolve a safe split-relative path below ``<split>/<folder>/`` inside the output directory."""
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError(f"{split_name} contains an empty or non-string file_name.")
    if "\\" in file_name:
        raise ValueError(
            f"{split_name} file_name must use portable POSIX separators: {file_name!r}."
        )

    relative_path = Path(file_name)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(
            f"{split_name} file_name must be a safe relative path: {file_name!r}."
        )
    expected_prefix = (split_name, folder)
    if len(relative_path.parts) < 3 or relative_path.parts[:2] != expected_prefix:
        raise ValueError(
            f"{split_name} file_name must stay below {split_name}/{folder}/: "
            f"{file_name!r}."
        )

    path = output_dir / relative_path
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"Referenced {kind} does not exist: {file_name!r}.") from exc

    resolved_output = output_dir.resolve()
    if resolved_output not in resolved.parents:
        raise ValueError(f"Referenced {kind} escapes output_dir: {file_name!r}.")
    if not resolved.is_file():
        raise ValueError(f"Referenced {kind} is not a file: {file_name!r}.")
    return resolved

def test_image_files(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    split_name: str,
    file_column: str = "file_name",
) -> dict[str, str]:
    """Require every manifest image to be safe, present, and fully decodable.

    Returns a mapping from manifest path to SHA-256 digest so callers can reuse
    the hashes for duplicate or lineage checks.
    """
    from PIL import Image, UnidentifiedImageError

    _require_dataframe(manifest_df, f"{split_name} manifest")
    _require_columns(
        manifest_df, [file_column], dataframe_name=f"{split_name} manifest"
    )
    root = Path(output_dir)
    if not root.is_dir():
        raise ValueError(f"output_dir is not a directory: {root}.")

    hashes: dict[str, str] = {}
    # Each distinct file is checked once, even when several rows reference it.
    for file_name in dict.fromkeys(manifest_df[file_column]):
        path = _resolve_image_path(root, file_name, split_name)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unreadable image: {file_name!r}: {exc}") from exc

        with path.open("rb") as stream:
            hashes[file_name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes

def test_image_directory_matches_manifest(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    split_name: str,
    file_column: str = "file_name",
) -> None:
    """Require an exact match between manifest paths and exported image files."""
    _require_dataframe(manifest_df, f"{split_name} manifest")
    _require_columns(
        manifest_df, [file_column], dataframe_name=f"{split_name} manifest"
    )
    root = Path(output_dir)
    image_dir = root / split_name / "images"
    expected = set(manifest_df[file_column].tolist())
    actual = {
        path.relative_to(root).as_posix()
        for path in image_dir.rglob("*")
        if path.is_file() or path.is_symlink()
    }

    missing = sorted(expected - actual, key=str)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"{split_name} image directory does not match its manifest; "
            f"missing files: {missing[:10]}, "
            f"files not declared in manifest: {unexpected[:10]}."
        )

def test_no_within_split_image_duplicates(
    file_hashes: dict[str, str], split_name: str
) -> None:
    """Reject different image paths with identical file bytes within a split."""
    paths_by_hash: dict[str, str] = {}
    for file_name, digest in file_hashes.items():
        if digest in paths_by_hash:
            raise ValueError(
                f"Found byte-identical images within {split_name}: "
                f"{paths_by_hash[digest]!r} and {file_name!r}."
            )
        paths_by_hash[digest] = file_name

def test_no_cross_split_image_duplicates(
    train_hashes: dict[str, str],
    test_hashes: dict[str, str],
) -> None:
    """Reject byte-identical image content shared across train and test."""
    train_by_hash = {digest: name for name, digest in train_hashes.items()}
    test_by_hash = {digest: name for name, digest in test_hashes.items()}
    shared_hashes = set(train_by_hash).intersection(test_by_hash)
    if shared_hashes:
        examples = [
            (train_by_hash[digest], test_by_hash[digest])
            for digest in sorted(shared_hashes)[:10]
        ]
        raise ValueError(
            f"Found {len(shared_hashes)} byte-identical image(s) across train and "
            f"test; examples: {examples}."
        )

def test_image_validation(
    output_dir: str | Path,
    target_col: str | None = None,
    *,
    multi_label: bool = False,
    list_columns: Sequence[str] | None = None,
    check_content_overlap: bool = True,
    file_column: str = "file_name",
    allow_repeated_files: bool = False,
) -> None:
    """Run generic gatekeeper checks for exported image train/test splits."""
    root = Path(output_dir)
    train_path = _split_manifest_path(root, "train")
    test_path = _split_manifest_path(root, "test")
    for path in (train_path, test_path):
        if not path.is_file():
            raise ValueError(f"Required image manifest is missing: {path}.")

    for split_name in ("train", "test"):
        image_dir = root / split_name / "images"
        if not image_dir.is_dir():
            raise ValueError(f"Required image directory is missing: {image_dir}.")
        if not any(path.is_file() for path in image_dir.rglob("*")):
            raise ValueError(f"Required image directory is empty: {image_dir}.")

    train_df = _read_manifest(train_path)
    test_df = _read_manifest(test_path)
    test_image_manifests(
        train_df,
        test_df,
        target_col,
        multi_label=multi_label,
        file_column=file_column,
        allow_repeated_files=allow_repeated_files,
    )
    _test_inline_list_columns(train_df, test_df, list_columns)
    train_hashes = test_image_files(train_df, root, "train", file_column)
    test_hashes = test_image_files(test_df, root, "test", file_column)
    test_image_directory_matches_manifest(train_df, root, "train", file_column)
    test_image_directory_matches_manifest(test_df, root, "test", file_column)
    test_no_within_split_image_duplicates(train_hashes, "train")
    test_no_within_split_image_duplicates(test_hashes, "test")
    if check_content_overlap:
        test_no_cross_split_image_duplicates(train_hashes, test_hashes)

    test_augmentation_preview(root)


def test_augmentation_preview(output_dir: str | Path) -> None:
    """Require a valid PNG preview whenever augmentation.csv is present."""
    from PIL import Image, UnidentifiedImageError

    root = Path(output_dir)
    if not (root / "augmentation.csv").is_file():
        return
    preview_path = root / "augmentation_preview.png"
    if not preview_path.is_file():
        raise ValueError(
            "augmentation.csv exists but augmentation_preview.png is missing."
        )
    try:
        with Image.open(preview_path) as preview:
            if preview.format != "PNG":
                raise ValueError("augmentation_preview.png must use PNG format.")
            preview.verify()
        with Image.open(preview_path) as preview:
            preview.load()
            if preview.width < 1 or preview.height < 1:
                raise ValueError("augmentation_preview.png has invalid dimensions.")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Unreadable augmentation preview: {exc}") from exc


# Audio validation

def test_audio_manifests(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str | None = None,
    *,
    multi_label: bool = False,
    file_column: str = "file_name",
) -> None:
    """Check manifest schemas and keys, plus optional classification targets."""
    test_image_manifests(
        train_df,
        test_df,
        target_col,
        multi_label=multi_label,
        file_column=file_column,
    )


def _resolve_audio_path(output_dir: Path, file_name: object, split_name: str) -> Path:
    """Resolve a safe audio path inside the output directory."""
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError(f"{split_name} contains an empty or non-string file_name.")
    if "\\" in file_name:
        raise ValueError(
            f"{split_name} file_name must use portable POSIX separators: {file_name!r}."
        )

    relative_path = Path(file_name)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(
            f"{split_name} file_name must be a safe relative path: {file_name!r}."
        )
    expected_prefix = (split_name, "audio")
    if len(relative_path.parts) < 3 or relative_path.parts[:2] != expected_prefix:
        raise ValueError(
            f"{split_name} file_name must stay below {split_name}/audio/: "
            f"{file_name!r}."
        )

    path = output_dir / relative_path
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"Referenced audio does not exist: {file_name!r}.") from exc

    resolved_output = output_dir.resolve()
    if resolved_output not in resolved.parents:
        raise ValueError(f"Referenced audio escapes output_dir: {file_name!r}.")
    if not resolved.is_file():
        raise ValueError(f"Referenced audio is not a file: {file_name!r}.")
    return resolved

def _has_audio_signature(path: Path, suffix: str) -> bool:
    """Check the file header against its declared audio format."""
    with path.open("rb") as stream:
        header = stream.read(64)
    if suffix == ".wav":
        return (
            len(header) >= 12
            and header[:4] in {b"RIFF", b"RF64"}
            and header[8:12] == b"WAVE"
        )
    if suffix in {".aif", ".aiff"}:
        return (
            len(header) >= 12
            and header[:4] == b"FORM"
            and header[8:12] in {b"AIFF", b"AIFC"}
        )
    if suffix == ".flac":
        return header.startswith(b"fLaC")
    if suffix == ".m4a":
        return len(header) >= 12 and header[4:8] == b"ftyp"
    if suffix == ".mp3":
        return header.startswith(b"ID3") or (
            len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
        )
    if suffix == ".aac":
        return header.startswith(b"ADIF") or (
            len(header) >= 2 and header[0] == 0xFF and header[1] & 0xF6 == 0xF0
        )
    if suffix == ".webm":
        return header.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in header
    if suffix == ".ogg":
        return header.startswith(b"OggS")
    if suffix == ".opus":
        return header.startswith(b"OggS") and b"OpusHead" in header
    return False

def _validate_wav_structure(path: Path, file_name: str) -> None:
    """Open and read WAV data, requiring positive audio dimensions."""
    import wave

    try:
        with wave.open(str(path), "rb") as stream:
            if (
                stream.getnchannels() <= 0
                or stream.getframerate() <= 0
                or stream.getsampwidth() <= 0
                or stream.getnframes() <= 0
            ):
                raise ValueError("WAV contains no usable audio frames")
            frames = stream.readframes(stream.getnframes())
            expected_bytes = (
                stream.getnframes() * stream.getnchannels() * stream.getsampwidth()
            )
            if len(frames) != expected_bytes:
                raise ValueError("WAV contains incomplete audio frames")
    except (EOFError, OSError, ValueError, wave.Error) as exc:
        raise ValueError(f"Unreadable audio: {file_name!r}: {exc}") from exc

def test_audio_files(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    split_name: str,
    file_column: str = "file_name",
) -> dict[str, str]:
    """Require every manifest audio asset to be safe, present, and recognizable."""
    _require_dataframe(manifest_df, f"{split_name} manifest")
    _require_columns(
        manifest_df, [file_column], dataframe_name=f"{split_name} manifest"
    )
    root = Path(output_dir)
    if not root.is_dir():
        raise ValueError(f"output_dir is not a directory: {root}.")

    hashes: dict[str, str] = {}
    for file_name in manifest_df[file_column]:
        path = _resolve_audio_path(root, file_name, split_name)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio extension for {file_name!r}: {suffix!r}."
            )
        if not _has_audio_signature(path, suffix):
            raise ValueError(
                f"Audio signature does not match extension for {file_name!r}."
            )
        if suffix == ".wav":
            _validate_wav_structure(path, file_name)
        with path.open("rb") as stream:
            hashes[file_name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes

def test_audio_directory_matches_manifest(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    split_name: str,
    file_column: str = "file_name",
) -> None:
    """Require an exact match between manifest paths and exported audio files."""
    _require_dataframe(manifest_df, f"{split_name} manifest")
    _require_columns(
        manifest_df, [file_column], dataframe_name=f"{split_name} manifest"
    )
    root = Path(output_dir)
    audio_dir = root / split_name / "audio"
    expected = set(manifest_df[file_column].tolist())
    actual = {
        path.relative_to(root).as_posix()
        for path in audio_dir.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    missing = sorted(expected - actual, key=str)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"{split_name} audio directory does not match its manifest; "
            f"missing files: {missing[:10]}, "
            f"files not declared in manifest: {unexpected[:10]}."
        )

def test_no_within_split_audio_duplicates(
    file_hashes: dict[str, str], split_name: str
) -> None:
    """Reject different audio paths with identical file bytes within a split."""
    paths_by_hash: dict[str, str] = {}
    for file_name, digest in file_hashes.items():
        if digest in paths_by_hash:
            raise ValueError(
                f"Found byte-identical audio files within {split_name}: "
                f"{paths_by_hash[digest]!r} and {file_name!r}."
            )
        paths_by_hash[digest] = file_name


def test_no_cross_split_audio_duplicates(
    train_hashes: dict[str, str],
    test_hashes: dict[str, str],
) -> None:
    """Reject byte-identical audio content shared across train and test."""
    train_by_hash = {digest: name for name, digest in train_hashes.items()}
    test_by_hash = {digest: name for name, digest in test_hashes.items()}
    shared_hashes = set(train_by_hash).intersection(test_by_hash)
    if shared_hashes:
        examples = [
            (train_by_hash[digest], test_by_hash[digest])
            for digest in sorted(shared_hashes)[:10]
        ]
        raise ValueError(
            f"Found {len(shared_hashes)} byte-identical audio file(s) across train "
            f"and test; examples: {examples}."
        )


def test_audio_validation(
    output_dir: str | Path,
    target_col: str | None = None,
    *,
    multi_label: bool = False,
    list_columns: Sequence[str] | None = None,
    check_content_overlap: bool = True,
    file_column: str = "file_name",
) -> None:
    """Run generic gatekeeper checks for exported audio train/test splits."""
    root = Path(output_dir)
    train_path = _split_manifest_path(root, "train")
    test_path = _split_manifest_path(root, "test")
    for path in (train_path, test_path):
        if not path.is_file():
            raise ValueError(f"Required audio manifest is missing: {path}.")

    for split_name in ("train", "test"):
        audio_dir = root / split_name / "audio"
        if not audio_dir.is_dir():
            raise ValueError(f"Required audio directory is missing: {audio_dir}.")
        if not any(path.is_file() for path in audio_dir.rglob("*")):
            raise ValueError(f"Required audio directory is empty: {audio_dir}.")

    train_df = _read_manifest(train_path)
    test_df = _read_manifest(test_path)
    test_audio_manifests(
        train_df,
        test_df,
        target_col,
        multi_label=multi_label,
        file_column=file_column,
    )
    _test_inline_list_columns(train_df, test_df, list_columns)
    train_hashes = test_audio_files(train_df, root, "train", file_column)
    test_hashes = test_audio_files(test_df, root, "test", file_column)
    test_audio_directory_matches_manifest(train_df, root, "train", file_column)
    test_audio_directory_matches_manifest(test_df, root, "test", file_column)
    test_no_within_split_audio_duplicates(train_hashes, "train")
    test_no_within_split_audio_duplicates(test_hashes, "test")
    if check_content_overlap:
        test_no_cross_split_audio_duplicates(train_hashes, test_hashes)

# Augmentation validation

def test_image_augmentation_pixels(
    output_dir: str | Path,
    parent_paths: dict[str, Sequence[str]],
) -> None:
    """Reject unchanged variants and pixel-identical variants sharing a parent."""
    from PIL import Image

    root = Path(output_dir)
    fingerprints = {}

    def pixel_fingerprint(file_name: str) -> tuple:
        """Mode, shape, dtype and pixel hash of an image (cached)."""
        if file_name not in fingerprints:
            # Variants written by ade_augment live in train/augmented/.
            folder = "augmented" if file_name.startswith("train/augmented/") else "images"
            path = _resolve_image_path(root, file_name, "train", folder=folder)
            with Image.open(path) as image:
                image.load()
                # Normalize ordinary color modes, preserving high-bit-depth samples.
                if image.mode in {
                    "1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "YCbCr", "HSV",
                }:
                    image = image.convert("RGBA")
                pixels = np.asarray(image)
                fingerprints[file_name] = (
                    image.mode, pixels.shape, str(pixels.dtype),
                    hashlib.sha256(pixels.tobytes()).hexdigest(),
                )
        return fingerprints[file_name]

    seen_by_parent = {}
    for variant, parents in parent_paths.items():
        if not parents:
            raise ValueError(f"Variant {variant!r} has no parent images.")
        variant_pixels = pixel_fingerprint(variant)
        for parent in set(parents):
            if variant_pixels == pixel_fingerprint(parent):
                raise ValueError(f"Variant {variant!r} has unchanged pixels from {parent!r}.")
            seen = seen_by_parent.setdefault(parent, {})
            if variant_pixels in seen:
                raise ValueError(
                    f"Variants {variant!r} and {seen[variant_pixels]!r} have identical "
                    f"pixels and share parent {parent!r}."
                )
            seen[variant_pixels] = variant

def test_augmentation_preserves_originals(
    original_train: pd.DataFrame,
    original_test: pd.DataFrame,
    augmented_train: pd.DataFrame,
    current_test: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    original_test_hashes: dict[str, str] | None = None,
    current_test_hashes: dict[str, str] | None = None,
) -> None:
    """Require retained training originals, added rows and unchanged evaluation.

    Keys must identify observations consistently before and after augmentation.
    For file-backed evaluation, pass both complete path-to-SHA-256 mappings.
    """
    columns = list(key_columns)
    if not columns:
        raise ValueError("At least one observation key column is required.")
    for name, frame in (
        ("Original training", original_train),
        ("Augmented training", augmented_train),
        ("Original test", original_test),
        ("Current test", current_test),
    ):
        _require_dataframe(frame, name)
        _require_columns(frame, columns, dataframe_name=name)
        if frame[columns].isna().any().any() or frame.duplicated(columns).any():
            raise ValueError(f"{name} observation keys must be complete and unique.")

    if list(original_train.columns) != list(augmented_train.columns):
        raise ValueError("Augmentation changed the training column schema.")
    before = original_train.set_index(columns)
    after = augmented_train.set_index(columns)
    if not before.index.isin(after.index).all():
        raise ValueError("Augmentation removed original training observations.")
    if len(after) <= len(before):
        raise ValueError("Augmentation must add training observations.")
    try:
        pd.testing.assert_frame_equal(
            before, after.loc[before.index], check_dtype=False, check_exact=True
        )
        pd.testing.assert_frame_equal(original_test, current_test, check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"Augmentation changed original observations: {exc}") from exc

    if original_test_hashes != current_test_hashes:
        raise ValueError("Evaluation file paths or SHA-256 hashes changed.")


def test_augmentation_audit_coverage(
    expected_keys: Sequence[str | int],
    audited_keys: Sequence[str | int],
    exported_training_keys: Sequence[str | int],
) -> None:
    """Require exactly one audit entry per expected variant or changed file.

    Pass observation keys for row audits, or flattened file paths for file audits.
    Derive expected keys independently from the before/after export comparison.
    """
    expected = set(expected_keys)
    audited = set(audited_keys)
    exported = set(exported_training_keys)
    if not expected:
        raise ValueError("No augmented observations or changed files were supplied.")
    if len(audited) != len(audited_keys):
        raise ValueError("Augmentation audit contains duplicate entries.")
    if expected != audited:
        raise ValueError(
            "Augmentation audit does not match generated variants; "
            f"missing: {sorted(expected - audited, key=str)[:10]}, "
            f"unexpected: {sorted(audited - expected, key=str)[:10]}."
        )
    if not audited <= exported:
        raise ValueError("Augmentation audit references items outside training.")


def test_augmentation_lineage(
    parent_keys: dict[str | int, Sequence[str | int]],
    recorded_parent_hashes: dict[str | int, Sequence[str]],
    recorded_result_hashes: dict[str | int, str],
    original_training_hashes: dict[str | int, str],
    exported_training_hashes: dict[str | int, str],
) -> None:
    """Check all audited parents and results against independently computed hashes.

    Mappings are keyed by variant. Parent lists include the original, Mixup
    partners and any additional parents from audit parameters, in the same order
    as their recorded hashes. Use file SHA-256 or the documented row serialization.
    """
    variants = set(parent_keys)
    if (
        not variants
        or variants != set(recorded_parent_hashes)
        or variants != set(recorded_result_hashes)
    ):
        raise ValueError("Lineage and recorded hashes must cover the same variants.")
    if variants & set(original_training_hashes):
        raise ValueError("Variants must have distinct keys from original training items.")
    for variant, parents in parent_keys.items():
        hashes = recorded_parent_hashes[variant]
        if not parents or len(parents) != len(hashes):
            raise ValueError(f"Incomplete parent references or hashes for {variant!r}.")
        for parent, recorded_hash in zip(parents, hashes):
            if parent not in original_training_hashes:
                raise ValueError(f"Parent {parent!r} is not an original training item.")
            expected_hash = original_training_hashes[parent]
            if parent not in exported_training_hashes:
                raise ValueError(f"Original parent {parent!r} is missing from training.")
            if (
                recorded_hash != expected_hash
                or exported_training_hashes[parent] != expected_hash
            ):
                raise ValueError(f"Parent hash mismatch for {parent!r}.")
        if variant not in exported_training_hashes:
            raise ValueError(f"Audited variant {variant!r} is missing from training.")
        if recorded_result_hashes[variant] != exported_training_hashes[variant]:
            raise ValueError(f"Result hash mismatch for {variant!r}.")


def test_augmentation_targets(
    original_train: pd.DataFrame,
    augmented_train: pd.DataFrame,
    parent_keys: dict[str | int, Sequence[str | int]],
    target_columns: Sequence[str],
    *,
    multi_label_columns: Sequence[str] = (),
) -> None:
    """Require variants and all their original parents to share protected targets.

    Index both tables by stable observation keys. Map each variant to every
    generating parent. Multi-label columns accept lists or Python list literals
    and compare label sets. Protected target values must be known.
    """
    targets = list(target_columns)
    multi_label = set(multi_label_columns)
    if not targets or not parent_keys or not multi_label <= set(targets):
        raise ValueError("Supply variants, protected targets and matching multi-label columns.")
    for name, frame in (("Original training", original_train), ("Augmented training", augmented_train)):
        _require_dataframe(frame, name)
        _require_columns(frame, targets, dataframe_name=name)
        if not frame.index.is_unique or frame.index.to_frame(index=False).isna().any().any():
            raise ValueError(f"{name} observation keys must be complete and unique.")
        test_unique_columns(frame, name)

    # Normalize only label sets; scalar targets retain their original values.
    def target_value(value, column):
        """Comparable target value; multi-label cells become label sets."""
        if column in multi_label:
            if isinstance(value, str):
                try:
                    value = ast.literal_eval(value)
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f"Invalid label list in {column!r}.") from exc
            if not isinstance(value, list):
                raise ValueError(f"Expected a label list in {column!r}.")
            if any(not pd.api.types.is_scalar(label) or pd.isna(label) for label in value):
                raise ValueError(f"Unknown or non-scalar label in {column!r}.")
            return frozenset(value)
        if not pd.api.types.is_scalar(value) or pd.isna(value):
            raise ValueError(f"Unknown or non-scalar target in {column!r}.")
        return value

    for variant, parents in parent_keys.items():
        if variant in original_train.index or variant not in augmented_train.index:
            raise ValueError(f"Variant {variant!r} must be a new exported training observation.")
        if not parents or any(parent not in original_train.index for parent in parents):
            raise ValueError(f"Variant {variant!r} requires original training parents.")
        for column in targets:
            result = target_value(augmented_train.at[variant, column], column)
            for parent in parents:
                expected = target_value(original_train.at[parent, column], column)
                if result != expected:
                    raise ValueError(
                        f"Target {column!r} differs between variant {variant!r} "
                        f"and parent {parent!r}."
                    )


# Time-series files (one or more per observation, multimodal skill)

SERIES_FOLDER = "series"
SERIES_SUFFIXES = {".csv": "csv", ".parquet": "parquet"}


def _series_references(
    manifest_df: pd.DataFrame, split_name: str, file_column: str
) -> list[list[str]]:
    """Per manifest row, the ordered list of series paths (a scalar becomes a one-item list)."""
    _require_dataframe(manifest_df, f"{split_name} manifest")
    _require_columns(manifest_df, [file_column], dataframe_name=f"{split_name} manifest")
    references = []
    for row_index, value in manifest_df[file_column].items():
        if isinstance(value, str) and not value.lstrip().startswith("["):
            items = [value]
        else:
            items = _cell_list(value, split_name, row_index, file_column)
        if not items:
            raise ValueError(f"{split_name} row {row_index} has no series file in {file_column!r}.")
        references.append([str(item) for item in items])
    lengths = {len(items) for items in references}
    if len(lengths) > 1:
        raise ValueError(
            f"{split_name} rows reference different numbers of series files in "
            f"{file_column!r}: {sorted(lengths)}; every observation needs the same streams."
        )
    return references


def _read_series(path: Path, file_name: str) -> pd.DataFrame:
    """Read one series file; only truly empty CSV fields count as missing."""
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    except Exception as exc:  # any parser error is a validation failure
        raise ValueError(f"Unreadable series file {file_name!r}: {exc}") from exc


def _require_increasing_time(frame: pd.DataFrame, time_col: str, file_name: str) -> None:
    """Require a strictly increasing numeric or datetime time column."""
    values = frame[time_col]
    if not is_numeric_dtype(values) or is_bool_dtype(values):
        try:
            values = pd.to_datetime(values, format="mixed")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Series file {file_name!r}: time column {time_col!r} is neither "
                "numeric nor parseable as datetimes."
            ) from exc
    if not values.is_monotonic_increasing or values.duplicated().any():
        raise ValueError(
            f"Series file {file_name!r}: time column {time_col!r} is not strictly increasing."
        )


def test_series_validation(
    output_dir: str | Path,
    time_col: str,
    *,
    file_column: str = "series_file_name",
    exclude_from_numeric: Sequence[str] | None = None,
    min_length: int = 2,
) -> dict:
    """Validate per-observation time-series files referenced by the manifests.

    Checks, per split: one reference (or one ordered list, the same length in
    every row) per observation; safe paths below ``<split>/series/`` in the
    manifest's format; each file referenced by exactly one row; the series
    directory holds exactly the referenced files; every file readable with at
    least ``min_length`` rows, unique column names, the same columns in the
    same order as every other file at its list position, a strictly increasing
    ``time_col``, numeric channels (except ``exclude_from_numeric``), no empty
    or infinite cells; and no byte-identical series files within or across
    splits. Raises ValueError at the first failure; returns a summary.
    """
    root = Path(output_dir)
    train_path = _split_manifest_path(root, "train")
    test_path = _split_manifest_path(root, "test")
    fmt = train_path.suffix.lstrip(".")
    excluded = set(exclude_from_numeric or ()) | {time_col}

    schemas: dict[int, list[str]] = {}
    hashes: dict[str, str] = {}
    lengths: list[int] = []
    summary: dict = {"format": fmt, "files": {}, "streams": 0}
    for split_name, manifest_path in (("train", train_path), ("test", test_path)):
        if not manifest_path.is_file():
            raise ValueError(f"Missing manifest: {manifest_path.name}.")
        references = _series_references(_read_manifest(manifest_path), split_name, file_column)
        summary["streams"] = len(references[0]) if references else 0
        referenced: set[str] = set()
        for items in references:
            for position, file_name in enumerate(items):
                if file_name in referenced:
                    raise ValueError(
                        f"{split_name} references series file {file_name!r} more than once; "
                        "each observation needs its own series file."
                    )
                referenced.add(file_name)
                path = _resolve_image_path(
                    root, file_name, split_name, folder=SERIES_FOLDER, kind="series file"
                )
                if SERIES_SUFFIXES.get(path.suffix.lower()) != fmt:
                    raise ValueError(
                        f"Series file {file_name!r} must use the manifest format (.{fmt})."
                    )
                frame = _read_series(path, file_name)
                if len(frame) < min_length:
                    raise ValueError(
                        f"Series file {file_name!r} has {len(frame)} rows; at least {min_length} expected."
                    )
                test_unique_columns(frame, f"Series file {file_name!r}")
                columns = [str(column) for column in frame.columns]
                expected = schemas.setdefault(position, columns)
                if columns != expected:
                    raise ValueError(
                        f"Series file {file_name!r} has columns {columns}; stream {position} "
                        f"files must all have {expected} in this order."
                    )
                _require_columns(frame, [time_col], dataframe_name=f"Series file {file_name!r}")
                empty = frame.isna() | frame.map(lambda v: isinstance(v, str) and not v.strip())
                if empty.to_numpy().any():
                    column = str(empty.any()[empty.any()].index[0])
                    raise ValueError(f"Series file {file_name!r} has empty cells in {column!r}.")
                for column in frame.columns:
                    if str(column) in excluded:
                        continue
                    values = frame[column]
                    if not is_numeric_dtype(values) or is_bool_dtype(values):
                        raise ValueError(
                            f"Series file {file_name!r}: channel {column!r} is not numeric; "
                            "pass non-channel columns in exclude_from_numeric."
                        )
                    if not np.isfinite(values.to_numpy(dtype=float)).all():
                        raise ValueError(f"Series file {file_name!r}: channel {column!r} has infinite values.")
                _require_increasing_time(frame, time_col, file_name)
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest in hashes:
                    raise ValueError(
                        f"Byte-identical series files {hashes[digest]!r} and {file_name!r}."
                    )
                hashes[digest] = file_name
                lengths.append(len(frame))
        series_dir = root / split_name / SERIES_FOLDER
        actual = {
            path.relative_to(root).as_posix()
            for path in series_dir.rglob("*")
            if path.is_file() or path.is_symlink()
        } if series_dir.is_dir() else set()
        unexpected = sorted(actual - referenced)
        if unexpected:
            raise ValueError(
                f"{split_name}/{SERIES_FOLDER}/ holds files not referenced by the manifest: "
                f"{unexpected[:10]}."
            )
        summary["files"][split_name] = len(referenced)
    ordered = sorted(lengths)
    summary["columns"] = {str(position): columns for position, columns in schemas.items()}
    summary["length"] = {
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "max": ordered[-1],
    } if ordered else {}
    return summary


def _split_manifest_path(root: Path, split_name: str) -> Path:
    """Return the split manifest in ``root`` (``train.csv`` or ``train.parquet``)."""
    candidates = [root / f"{split_name}.{fmt}" for fmt in OUTPUT_FORMATS]
    existing = [path for path in candidates if path.is_file()]
    if len(existing) > 1:
        raise ValueError(
            f"Found several {split_name} manifests; keep exactly one: "
            f"{[path.name for path in existing]}."
        )
    return existing[0] if existing else candidates[0]


def _read_manifest(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet manifest."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)

