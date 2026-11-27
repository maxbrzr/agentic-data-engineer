"""Host-side validation of generated Croissant metadata."""

import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from ..contracts import OUTPUT_FORMATS

NUMERIC_CROISSANT_TYPES = {
    "sc:Float",
    "sc:Integer",
    "cr:Float16",
    "cr:Float32",
    "cr:Float64",
    "cr:Int8",
    "cr:Int16",
    "cr:Int32",
    "cr:Int64",
    "cr:UInt8",
    "cr:UInt16",
    "cr:UInt32",
    "cr:UInt64",
}
DATETIME_CROISSANT_TYPES = {"sc:DateTime", "sc:Date", "sc:Time"}

def _load_croissant(json_path: str | Path) -> tuple[Path, dict]:
    """Read a Croissant JSON file; returns (path, document)."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as stream:
        return path, json.load(stream)


def _as_list(value):
    """Normalize a value that may be missing, scalar or a list to a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _record_sets(metadata: dict) -> list[dict]:
    """All record sets of a Croissant document."""
    return _as_list(metadata.get("recordSet"))


def _record_set_by_name(metadata: dict, name: str) -> dict | None:
    """The record set with the given name, or None."""
    for record_set in _record_sets(metadata):
        if record_set.get("name") == name:
            return record_set
    return None


def _record_set_names(metadata: dict) -> set[str]:
    """Names of all record sets."""
    return {
        record_set.get("name")
        for record_set in _record_sets(metadata)
        if record_set.get("name")
    }


def _field_map(record_set: dict) -> dict[str, dict]:
    """Fields of a record set by name."""
    return {
        field.get("name"): field
        for field in _as_list(record_set.get("field"))
        if field.get("name")
    }


def _distribution_entries(metadata: dict) -> list[dict]:
    """All distribution entries (FileObject/FileSet)."""
    return _as_list(metadata.get("distribution"))


def _distribution_file_names(metadata: dict) -> set[str]:
    """File names referenced by the distribution."""
    names = set()
    for item in _distribution_entries(metadata):
        for key in ("name", "contentUrl", "@id"):
            value = item.get(key)
            if value:
                names.add(Path(str(value)).name)
    return names


def _distribution_by_id(metadata: dict) -> dict[str, dict]:
    """Distribution entries by ``@id``."""
    return {
        item["@id"]: item for item in _distribution_entries(metadata) if item.get("@id")
    }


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


def _manifest_columns(path: Path) -> list[str]:
    """Column names of a CSV or Parquet manifest."""
    if path.suffix == ".parquet":
        if not path.exists():
            raise ValueError(f"Parquet file is missing: {path}.")
        import pyarrow.parquet as pq

        return list(pq.read_schema(path).names)
    return _csv_columns(path)


def _csv_columns(csv_path: Path) -> list[str]:
    """Header of a CSV file."""
    if not csv_path.exists():
        raise ValueError(f"CSV file is missing: {csv_path}.")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        try:
            return next(csv.reader(stream))
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_path}.") from exc


def _local_distribution_path(json_path: Path, item: dict) -> Path:
    """Resolve a distribution's ``contentUrl`` to a local file next to the metadata."""
    content_url = str(item.get("contentUrl", "")).strip()
    if not content_url:
        raise ValueError(
            f"Distribution {item.get('@id', '<unknown>')!r} has no contentUrl."
        )
    parsed = urlparse(content_url)
    if parsed.scheme or parsed.netloc:
        raise ValueError(
            f"Generated distribution must reference a local file: {content_url!r}."
        )

    candidate = (json_path.parent / content_url).resolve()
    output_root = json_path.parent.resolve()
    if candidate != output_root and output_root not in candidate.parents:
        raise ValueError(
            f"Distribution path escapes the output directory: {content_url!r}."
        )
    return candidate


# Croissant validation

def test_croissant_format(json_path: str | Path) -> None:
    """Require metadata that the ML Croissant library can load."""
    import mlcroissant as mlc

    try:
        dataset = mlc.Dataset(json_path)
        if not dataset.metadata.record_sets:
            raise ValueError("Croissant metadata contains no record sets.")
    except Exception as exc:
        raise ValueError(f"Invalid ML Croissant metadata: {exc}") from exc


def test_croissant_data_binding(
    json_path: str | Path,
    record_set_name: str = "train",
) -> None:
    """Require ML Croissant to read at least one record from a record set."""
    import mlcroissant as mlc

    try:
        dataset = mlc.Dataset(json_path)
        first_row = next(iter(dataset.records(record_set=record_set_name)))
        if not first_row:
            raise ValueError("The bound CSV appears to be empty.")
    except StopIteration as exc:
        raise ValueError(f"Record set {record_set_name!r} is empty.") from exc
    except FileNotFoundError as exc:
        raise ValueError("A file declared by Croissant does not exist.") from exc
    except Exception as exc:
        raise ValueError(
            f"Croissant data binding failed for record set {record_set_name!r}: {exc}"
        ) from exc


def test_croissant_has_train_and_test(json_path: str | Path) -> None:
    """Require train and test record sets."""
    _path, metadata = _load_croissant(json_path)
    missing = {"train", "test"} - _record_set_names(metadata)
    if missing:
        raise ValueError(f"Croissant record sets are missing: {sorted(missing)}.")


def test_croissant_distribution_references_train_and_test(
    json_path: str | Path,
) -> None:
    """Require train and test manifest distribution entries."""
    path, metadata = _load_croissant(json_path)
    expected = {
        _split_manifest_path(path.parent, split_name).name
        for split_name in ("train", "test")
    }
    missing = expected - _distribution_file_names(metadata)
    if missing:
        raise ValueError(
            f"Croissant distributions are missing files: {sorted(missing)}."
        )


def test_croissant_file_objects(json_path: str | Path) -> None:
    """Require complete, uniquely identified FileObject and FileSet entries."""
    path, metadata = _load_croissant(json_path)
    entries = _distribution_entries(metadata)
    if not entries:
        raise ValueError("Croissant distribution is empty.")

    ids = [item.get("@id") for item in entries]
    duplicate_ids = sorted(
        {item_id for item_id in ids if item_id and ids.count(item_id) > 1}
    )
    if duplicate_ids:
        raise ValueError(
            f"Croissant distribution contains duplicate @id values: {duplicate_ids}."
        )

    for item in entries:
        item_type = item.get("@type")
        if item_type == "cr:FileObject":
            required = {"@id", "name", "contentUrl", "encodingFormat", "sha256"}
            missing = sorted(
                key for key in required if not str(item.get(key, "")).strip()
            )
            if missing:
                raise ValueError(
                    f"Distribution {item.get('@id', '<unknown>')!r} is missing "
                    f"fields: {missing}."
                )
            file_path = _local_distribution_path(path, item)
            if not file_path.is_file():
                raise ValueError(f"Distribution file does not exist: {file_path}.")
        elif item_type == "cr:FileSet":
            required = {"@id", "name", "encodingFormat", "includes"}
            missing = sorted(
                key for key in required if not item.get(key)
            )
            if missing:
                raise ValueError(
                    f"Distribution {item.get('@id', '<unknown>')!r} is missing "
                    f"fields: {missing}."
                )
            if not any(path.parent.glob(str(item["includes"]))):
                raise ValueError(
                    f"FileSet {item['@id']!r} matches no file: {item['includes']!r}."
                )
        else:
            raise ValueError(
                f"Distribution {item.get('@id', '<unknown>')!r} has unsupported "
                f"type {item_type!r}."
            )


def test_croissant_hashes_match_files(json_path: str | Path) -> None:
    """Require every declared SHA-256 hash to match its local file."""
    path, metadata = _load_croissant(json_path)
    for item in _distribution_entries(metadata):
        if item.get("@type") == "cr:FileSet":
            continue  # globs over many files; the processor check covers their bytes
        file_path = _local_distribution_path(path, item)
        if not file_path.is_file():
            raise ValueError(f"Distribution file does not exist: {file_path}.")
        expected = str(item.get("sha256", "")).strip().lower()
        if len(expected) != 64 or any(
            char not in "0123456789abcdef" for char in expected
        ):
            raise ValueError(
                f"Invalid SHA-256 value for {file_path.name}: {expected!r}."
            )

        digest = hashlib.sha256()
        with file_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {file_path.name}: expected {expected}, actual {actual}."
            )


def test_croissant_csv_columns_are_declared(json_path: str | Path) -> None:
    """Require every CSV column to have a matching Croissant field."""
    path, metadata = _load_croissant(json_path)
    for split_name in ("train", "test"):
        record_set = _record_set_by_name(metadata, split_name)
        if record_set is None:
            raise ValueError(f"Croissant record set is missing: {split_name!r}.")

        csv_columns = _manifest_columns(_split_manifest_path(path.parent, split_name))
        duplicate_columns = sorted(
            {column for column in csv_columns if csv_columns.count(column) > 1}
        )
        if duplicate_columns:
            raise ValueError(
                f"{split_name}.csv contains duplicate columns: {duplicate_columns}."
            )
        missing = set(csv_columns) - set(_field_map(record_set))
        if missing:
            raise ValueError(
                f"CSV columns are missing from record set {split_name!r}: {sorted(missing)}."
            )


def test_croissant_has_no_extra_fields(json_path: str | Path) -> None:
    """Reject Croissant fields that do not exist in the corresponding CSV."""
    path, metadata = _load_croissant(json_path)
    for split_name in ("train", "test"):
        record_set = _record_set_by_name(metadata, split_name)
        if record_set is None:
            raise ValueError(f"Croissant record set is missing: {split_name!r}.")

        csv_columns = set(
            _manifest_columns(_split_manifest_path(path.parent, split_name))
        )
        extra = set(_field_map(record_set)) - csv_columns
        if extra:
            raise ValueError(
                f"Croissant fields have no CSV column in {split_name!r}: {sorted(extra)}."
            )


def test_croissant_field_sources(json_path: str | Path) -> None:
    """Require every field to bind its exact CSV column and matching FileObject."""
    path, metadata = _load_croissant(json_path)
    distributions = _distribution_by_id(metadata)

    for split_name in ("train", "test"):
        record_set = _record_set_by_name(metadata, split_name)
        if record_set is None:
            raise ValueError(f"Croissant record set is missing: {split_name!r}.")
        expected_file = _split_manifest_path(path.parent, split_name).name

        for field_name, field in _field_map(record_set).items():
            source = field.get("source")
            if not isinstance(source, dict):
                raise ValueError(
                    f"Field {field_name!r} in {split_name!r} has no valid source object."
                )
            file_object = source.get("fileObject")
            extract = source.get("extract")
            file_id = file_object.get("@id") if isinstance(file_object, dict) else None
            column = extract.get("column") if isinstance(extract, dict) else None
            if file_id not in distributions:
                raise ValueError(
                    f"Field {field_name!r} references unknown FileObject {file_id!r}."
                )
            referenced_path = _local_distribution_path(path, distributions[file_id])
            if referenced_path.name != expected_file:
                raise ValueError(
                    f"Field {field_name!r} in {split_name!r} references "
                    f"{referenced_path.name!r}, expected {expected_file!r}."
                )
            if column != field_name:
                raise ValueError(
                    f"Field {field_name!r} extracts column {column!r}; "
                    "the names must match exactly."
                )


def test_croissant_time_is_datetime(
    json_path: str | Path,
    time_col: str,
) -> None:
    """Require an explicitly selected time field to use a datetime Croissant type."""
    _path, metadata = _load_croissant(json_path)
    for split_name in ("train", "test"):
        record_set = _record_set_by_name(metadata, split_name)
        if record_set is None:
            raise ValueError(f"Croissant record set is missing: {split_name!r}.")

        field = _field_map(record_set).get(time_col)
        if field is None:
            raise ValueError(
                f"Time column {time_col!r} is missing from {split_name!r}."
            )
        data_type = field.get("dataType")
        if data_type not in DATETIME_CROISSANT_TYPES:
            raise ValueError(
                f"Time column {time_col!r} in {split_name!r} uses {data_type!r}; "
                f"expected one of {sorted(DATETIME_CROISSANT_TYPES)}."
            )


def test_croissant_numeric_columns_have_numeric_types(
    json_path: str | Path,
    time_col: str | None = None,
) -> None:
    """Require numeric CSV columns to use numeric Croissant types."""
    path, metadata = _load_croissant(json_path)
    for split_name in ("train", "test"):
        record_set = _record_set_by_name(metadata, split_name)
        if record_set is None:
            raise ValueError(f"Croissant record set is missing: {split_name!r}.")
        # A column is numeric only if it is numeric in every chunk; a leading
        # sample can miss later non-numeric values (e.g. mixed codes).
        numeric_columns: list[str] | None = None
        manifest_path = _split_manifest_path(path.parent, split_name)
        chunks = (
            [pd.read_parquet(manifest_path)]
            if manifest_path.suffix == ".parquet"
            else pd.read_csv(manifest_path, chunksize=100_000)
        )
        for chunk in chunks:
            chunk_numeric = set(chunk.select_dtypes(include=["number"]).columns)
            if numeric_columns is None:
                numeric_columns = [c for c in chunk.columns if c in chunk_numeric]
            else:
                numeric_columns = [c for c in numeric_columns if c in chunk_numeric]
        fields = _field_map(record_set)
        bad_types = []
        for column in numeric_columns or []:
            if time_col is not None and column == time_col:
                continue
            field = fields.get(column)
            data_type = None if field is None else field.get("dataType")
            if data_type not in NUMERIC_CROISSANT_TYPES:
                bad_types.append((column, data_type or "missing field"))

        if bad_types:
            raise ValueError(
                f"Numeric CSV columns use invalid Croissant types in "
                f"{split_name!r}: {bad_types}."
            )


def test_croissant_all(
    json_path: str | Path,
    time_col: str | None = None,
) -> None:
    """Run all generic Croissant checks and optionally validate a datetime column."""
    test_croissant_format(json_path)
    test_croissant_has_train_and_test(json_path)
    test_croissant_distribution_references_train_and_test(json_path)
    test_croissant_file_objects(json_path)
    test_croissant_hashes_match_files(json_path)
    test_croissant_csv_columns_are_declared(json_path)
    test_croissant_has_no_extra_fields(json_path)
    test_croissant_field_sources(json_path)
    if time_col is not None:
        test_croissant_time_is_datetime(json_path, time_col)
    test_croissant_numeric_columns_have_numeric_types(json_path, time_col)
    test_croissant_data_binding(json_path, "train")
    test_croissant_data_binding(json_path, "test")
