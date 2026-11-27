"""Deterministic, audited training-data augmentation for ADE dataset packages.

The library is vendored into every augmented dataset package, so it depends
only on numpy, pandas, pyarrow, Pillow and scikit-learn and never imports the
pipeline. ``augment.py`` uses exactly three entry points::

    aug = Augmenter(split_dir, seed=42, target="label")
    aug.apply(image.horizontal_flip, copies=1, where={"label": "scratch"})
    aug.write()

``write()`` leaves ``train.<fmt>``, ``test.<fmt>`` and existing assets
untouched and adds ``train_augmented.<fmt>``, ``augmentation.csv`` and
``train/augmented/``. Every variant gets a seed derived from the run seed, so
the same inputs always give byte-identical outputs.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

SPLIT_FORMATS = ("csv", "parquet")
AUDIT_NAME = "augmentation.csv"
AUGMENTED_DIR = PurePosixPath("train") / "augmented"
AUDIT_COLUMNS = (
    "row_index",
    "parent_row_indices",
    "technique",
    "call",
    "variant",
    "seed",
    "parameters",
    "file_name",
    "parent_file_names",
    "parent_sha256",
    "sha256",
)
# Columns whose content a geometric transform (flip, rotation, time shift) would
# invalidate. The library supports no annotation transforms yet.
_ANNOTATION_HINTS = ("_file_name", "mask", "bbox", "box", "polygon", "onset", "offset", "segment")
_INTEGER_TEXT = re.compile(r"[+-]?\d+\Z")
# Generated and recorded floats are rounded to this many significant digits:
# numpy builds differ in the last bit across platforms (e.g. FMA use), and the
# outputs must be byte-identical on the agent's machine and in the check.
SIGNIFICANT_DIGITS = 10


def stable_float(value: float) -> float:
    """Round to SIGNIFICANT_DIGITS so last-bit platform differences vanish."""
    return float(f"{float(value):.{SIGNIFICANT_DIGITS}g}")


def uniform(rng: np.random.Generator) -> float:
    """Exact uniform in [0, 1) from integer bits (identical on every platform)."""
    return int(rng.integers(0, 2**53)) / 2**53


def normal(rng: np.random.Generator, std: float = 1.0) -> float:
    """Standard Box-Muller from exact uniforms, rounded to stable precision."""
    u1 = 1.0 - uniform(rng)  # (0, 1]
    u2 = uniform(rng)
    return stable_float(std * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))


@dataclass(frozen=True)
class Method:
    """One augmentation technique. Create via the modality modules, not directly."""

    name: str
    kind: str  # "file": per asset, "row": per table row, "set": generated from several rows
    func: Callable[..., Any] = field(repr=False)
    parameters: frozenset[str]
    required: frozenset[str] = frozenset()
    suffixes: frozenset[str] | None = None
    geometric: bool = False
    files: bool = False  # a set method that writes new assets

    def __call__(self, *args, **kwargs):  # pragma: no cover - guard
        """Methods are applied through ``aug.apply``; calling them directly is an error."""
        raise TypeError(f"Use aug.apply({self.name}, ...) instead of calling it.")


def method(
    name: str,
    kind: str,
    *,
    parameters: Iterable[str] = (),
    required: Iterable[str] = (),
    suffixes: Iterable[str] | None = None,
    geometric: bool = False,
    files: bool = False,
) -> Callable[[Callable[..., Any]], Method]:
    """Decorator that turns a function into a :class:`Method` with its allowed parameters."""
    def wrap(func: Callable[..., Any]) -> Method:
        """Wrap the decorated function in a :class:`Method`."""
        return Method(
            name=name,
            kind=kind,
            func=func,
            parameters=frozenset(parameters),
            required=frozenset(required),
            suffixes=frozenset(suffixes) if suffixes is not None else None,
            geometric=geometric,
            files=files,
        )

    return wrap


def derive_seed(seed: int, *parts: object) -> int:
    """Stable 63-bit seed from the run seed and a variant's identity."""
    text = "\x1f".join(str(part) for part in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") >> 1


def draw(rng: np.random.Generator, value: Any, name: str) -> float:
    """A scalar stays fixed; ``[low, high]`` is sampled uniformly per variant."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{name} must be a number or [low, high].")
        low, high = (float(value[0]), float(value[1]))
        if low > high:
            raise ValueError(f"{name}: low {low} exceeds high {high}.")
        return stable_float(low + uniform(rng) * (high - low))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or [low, high].")
    return float(value)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_row(values: Sequence[Any]) -> str:
    """SHA-256 of a manifest row (values serialized as a JSON list of strings)."""
    text = json.dumps([_plain(value) for value in values], ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    """Convert numpy values to plain Python and round floats to stable precision."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return stable_float(value) if math.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _json(value: Any) -> str:
    """Compact, key-sorted JSON used in ``augmentation.csv`` cells."""
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class Table:
    """The training manifest as rows; originals are never rewritten."""

    def __init__(self, split_dir: Path) -> None:
        """Load ``train.<fmt>`` from the split directory (CSV kept as raw text)."""
        present = [fmt for fmt in SPLIT_FORMATS if (split_dir / f"train.{fmt}").is_file()]
        if len(present) != 1:
            raise ValueError(
                f"Expected exactly one of train.csv / train.parquet in {split_dir}, found {present}."
            )
        self.format = present[0]
        self.path = split_dir / f"train.{self.format}"
        if self.format == "csv":
            self.raw = self.path.read_bytes()
            frame = pd.read_csv(io.BytesIO(self.raw), dtype=str, keep_default_na=False, na_filter=False)
        else:
            self.raw = b""
            frame = pd.read_parquet(self.path)
        if frame.empty:
            raise ValueError("The training manifest has no rows.")
        self.frame = frame
        self.columns = [str(column) for column in frame.columns]
        self.rows: list[dict[str, Any]] = frame.to_dict("records")
        self._integer = {column: self._is_integer(column) for column in self.columns}
        self.target: str | None = None

    def _is_integer(self, column: str) -> bool:
        """Whether every value of a column is an integer (so generated values are rounded)."""
        if self.format == "csv":
            return all(_INTEGER_TEXT.match(str(row[column])) for row in self.rows)
        return pd.api.types.is_integer_dtype(self.frame[column])

    def number(self, row: Mapping[str, Any], column: str) -> float:
        """Read a cell as a finite float; raise for non-numeric values."""
        if column not in self.columns:
            raise ValueError(f"Unknown column {column!r}.")
        try:
            value = float(row[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {column!r} is not numeric: {row[column]!r}.") from exc
        if not np.isfinite(value):
            raise ValueError(f"Column {column!r} has a non-finite value.")
        return value

    def set_number(self, row: dict[str, Any], column: str, value: float) -> None:
        """Store a generated value; integer columns stay integer (rounded half-even)."""
        if self._integer[column]:
            number: Any = int(np.rint(value))
        else:
            number = stable_float(value)
        row[column] = (repr(number) if self.format == "csv" else number)

    def values(self, row: Mapping[str, Any]) -> list[Any]:
        """The row's values in column order."""
        return [row[column] for column in self.columns]

    def write(self, path: Path, new_rows: Sequence[Mapping[str, Any]]) -> None:
        """Write ``train_augmented.<fmt>``: the original rows unchanged, then ``new_rows``."""
        if self.format == "csv":
            terminator = "\r\n" if b"\r\n" in self.raw else "\n"
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator=terminator)
            for row in new_rows:
                writer.writerow(["" if row[c] is None else row[c] for c in self.columns])
            prefix = self.raw if self.raw.endswith(b"\n") else self.raw + terminator.encode()
            path.write_bytes(prefix + buffer.getvalue().encode("utf-8"))
            return
        added = pd.DataFrame(list(new_rows), columns=self.frame.columns)
        combined = pd.concat([self.frame, added], ignore_index=True)
        combined = combined.astype(self.frame.dtypes.to_dict())
        combined.to_parquet(path, index=False)


def _matches(row: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    """Whether a row matches a ``where`` filter (value or list of values per column)."""
    if not where:
        return True
    for column, wanted in where.items():
        options = wanted if isinstance(wanted, (list, tuple, set, frozenset)) else [wanted]
        if str(row[column]) not in {str(option) for option in options}:
            return False
    return True


class SetContext:
    """What a set method (several parents per variant) may use."""

    def __init__(self, augmenter: "Augmenter", call_index: int, name: str) -> None:
        """Bind the context to one ``apply`` call of an Augmenter."""
        self._augmenter = augmenter
        self._call = call_index
        self._name = name
        self.table = augmenter.table
        self.file_column = augmenter.file_column

    def seed_for(self, *parts: object) -> int:
        """Seed for one variant, derived from the run seed, the call and ``parts``."""
        return derive_seed(self._augmenter.seed, self._call, self._name, *parts)

    def asset(self, row_index: int) -> Path:
        """Absolute path of an original row's asset."""
        return self._augmenter._asset(row_index, self._name)

    def new_asset(self, row_index: int, variant: object) -> tuple[str, Path]:
        """(manifest path, absolute path) for a variant derived from ``row_index``."""
        return self._augmenter._new_asset(row_index, self._call, self._name, variant)


@dataclass(frozen=True)
class _Call:
    """One recorded ``aug.apply(...)`` call."""
    method: Method
    copies: int
    where: Mapping[str, Any] | None
    params: Mapping[str, Any]


class Augmenter:
    """Collects augmentation calls and writes the augmented training split."""

    def __init__(
        self,
        split_dir: str | Path,
        *,
        seed: int,
        target: str | None = None,
        file_column: str | None = None,
    ) -> None:
        """Open the split directory's training manifest and find the file column."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int.")
        self.split_dir = Path(split_dir).resolve()
        self.seed = seed
        self.table = Table(self.split_dir)
        columns = self.table.columns
        if target is not None and target not in columns:
            raise ValueError(f"Target {target!r} is not a manifest column.")
        self.table.target = target
        if file_column is None:
            candidates = [c for c in columns if c.endswith("_file_name")]
            if len(candidates) > 1:
                raise ValueError(
                    f"Several file columns {candidates}; pass file_column= explicitly."
                )
            file_column = candidates[0] if candidates else None
        elif file_column not in columns:
            raise ValueError(f"File column {file_column!r} is not a manifest column.")
        self.file_column = file_column
        self._calls: list[_Call] = []

    def apply(
        self,
        method: Method,
        *,
        copies: int = 1,
        where: Mapping[str, Any] | None = None,
        **params: Any,
    ) -> None:
        """Record one augmentation call after validating method, parameters and filter."""
        if not isinstance(method, Method):
            raise TypeError("apply() takes a method from ade_augment.image/audio/tabular.")
        if isinstance(copies, bool) or not isinstance(copies, int) or copies < 1:
            raise ValueError("copies must be a positive int.")
        if method.kind == "set" and copies != 1:
            raise ValueError(f"{method.name} sets counts via balance/target_counts, not copies.")
        unknown = set(params) - method.parameters
        if unknown:
            raise ValueError(
                f"{method.name} does not accept {sorted(unknown)}; allowed: {sorted(method.parameters)}."
            )
        missing = method.required - set(params)
        if missing:
            raise ValueError(f"{method.name} requires {sorted(missing)}.")
        for column in (where or {}):
            if column not in self.table.columns:
                raise ValueError(f"where: unknown column {column!r}.")
        if method.kind == "file" or method.files:
            if self.file_column is None:
                raise ValueError(f"{method.name} needs a <modality>_file_name column.")
        if method.geometric:
            blocked = [
                c for c in self.table.columns
                if c != self.file_column and any(h in c.lower() for h in _ANNOTATION_HINTS)
            ]
            if blocked:
                raise ValueError(
                    f"{method.name} would invalidate annotation column(s) {blocked}; "
                    "annotation-aware augmentation is not supported yet."
                )
        self._calls.append(_Call(method, copies, dict(where) if where else None, dict(params)))

    # -- writing ---------------------------------------------------------------------

    def write(self) -> None:
        """Generate every variant and write ``train_augmented.<fmt>``, ``augmentation.csv`` and the assets."""
        if not self._calls:
            raise ValueError("No augmentation was applied; call aug.apply(...) first.")
        rows = self.table.rows
        augmented_root = self.split_dir / AUGMENTED_DIR
        if self.file_column is not None:
            for row in rows:
                if str(row[self.file_column]).startswith(f"{AUGMENTED_DIR}/"):
                    raise ValueError(f"Original asset inside {AUGMENTED_DIR}/: {row[self.file_column]}.")
        # Reruns must not depend on earlier outputs.
        shutil.rmtree(augmented_root, ignore_errors=True)

        new_rows: list[dict[str, Any]] = []
        audit: list[list[Any]] = []
        first_index = len(rows)

        for call_index, call in enumerate(self._calls):
            sources = [i for i, row in enumerate(rows) if _matches(row, call.where)]
            if not sources:
                raise ValueError(f"Call {call_index} ({call.method.name}) selects no training rows.")
            method_ = call.method
            if method_.kind == "set":
                if method_.files and self.file_column is None:
                    raise ValueError(f"{method_.name} needs a <modality>_file_name column.")
                context = SetContext(self, call_index, method_.name)
                generated = method_.func(context, sources, **call.params)
                for variant, (row, parents, seed, realized) in enumerate(generated):
                    index = first_index + len(new_rows)
                    if method_.files:
                        audit.append(self._set_file_audit(
                            index, parents, method_.name, call_index, variant, seed, realized, row,
                        ))
                    else:
                        audit.append(self._row_audit(
                            index, parents, method_.name, call_index, variant, seed, realized, row,
                        ))
                    new_rows.append(row)
                continue

            for source in sources:
                for variant in range(call.copies):
                    seed = derive_seed(self.seed, call_index, method_.name, source, variant)
                    rng = np.random.default_rng(seed)
                    row = dict(rows[source])
                    if method_.kind == "file":
                        entry = self._file_variant(
                            call_index, method_, source, variant, seed, rng, row, call.params,
                        )
                        audit.append([first_index + len(new_rows), *entry])
                    else:
                        realized = method_.func(self.table, row, rng, **call.params)
                        audit.append(self._row_audit(
                            first_index + len(new_rows), [source], method_.name, call_index,
                            variant, seed, realized, row,
                        ))
                    new_rows.append(row)

        self.table.write(self.split_dir / f"train_augmented.{self.table.format}", new_rows)
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(AUDIT_COLUMNS)
        writer.writerows(audit)
        (self.split_dir / AUDIT_NAME).write_text(buffer.getvalue(), encoding="utf-8")

    def _row_audit(self, index, parents, name, call, variant, seed, realized, row) -> list[Any]:
        """Audit row for a variant that is a table row (no asset file)."""
        parent_hashes = [sha256_row(self.table.values(self.table.rows[p])) for p in parents]
        return [
            index, _json(list(parents)), name, call, variant, seed, _json(realized or {}),
            "", "[]", _json(parent_hashes), sha256_row(self.table.values(row)),
        ]

    def _asset(self, row_index: int, name: str, suffixes: frozenset[str] | None = None) -> Path:
        """Absolute path of an original row's asset, checking its suffix."""
        original = str(self.table.rows[row_index][self.file_column])
        relative = self._safe_relative(original)
        if suffixes is not None and relative.suffix.lower() not in suffixes:
            raise ValueError(f"{name} does not support {relative.suffix!r} files ({original}).")
        path = self.split_dir / relative
        if not path.is_file():
            raise ValueError(f"Asset {original} does not exist in {self.split_dir}.")
        return path

    def _new_asset(self, row_index: int, call: int, name: str, variant: object) -> tuple[str, Path]:
        """Collision-free manifest path and absolute path for a new variant asset."""
        relative = self._safe_relative(str(self.table.rows[row_index][self.file_column]))
        parts = relative.parts[1:] if relative.parts[0] == "train" else relative.parts
        short = name.rsplit(".", 1)[-1]
        new_relative = AUGMENTED_DIR.joinpath(
            *parts[:-1], f"{relative.stem}__c{call}-{short}-{variant}{relative.suffix}"
        )
        target = self.split_dir / new_relative
        if target.exists():
            raise ValueError(f"Augmented file name collision: {new_relative}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(new_relative), target

    def _set_file_audit(self, index, parents, name, call, variant, seed, realized, row) -> list[Any]:
        """Audit row for a file variant produced by a set method (e.g. Mixup)."""
        column = self.file_column
        new_name = str(row[column])
        parent_names = [str(self.table.rows[p][column]) for p in parents]
        return [
            index, _json(list(parents)), name, call, variant, seed, _json(realized or {}),
            new_name, _json(parent_names),
            _json([sha256_file(self.split_dir / n) for n in parent_names]),
            sha256_file(self.split_dir / new_name),
        ]

    def _file_variant(self, call, method_, source, variant, seed, rng, row, params) -> list[Any]:
        """Produce one file variant with a per-row method and return its audit fields."""
        column = self.file_column
        original = str(row[column])
        source_path = self._asset(source, method_.name, method_.suffixes)
        new_relative, target = self._new_asset(source, call, method_.name, variant)
        realized = method_.func(source_path, target, rng, **params)
        row[column] = str(new_relative)
        return [
            _json([source]), method_.name, call, variant, seed, _json(realized or {}),
            str(new_relative), _json([original]), _json([sha256_file(source_path)]),
            sha256_file(target),
        ]

    def _safe_relative(self, value: str) -> PurePosixPath:
        """Validate a manifest path (scalar, relative, no ``..``)."""
        if value.startswith("[") or not value:
            raise ValueError(f"Only scalar file paths are supported, got {value!r}.")
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Asset path must be relative to the split directory: {value!r}.")
        return relative
