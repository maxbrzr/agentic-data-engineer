"""Tabular and time-series augmentation on numeric columns.

Generated values in integer columns are rounded (half to even) so column types
never change. Columns not listed in ``columns`` are copied from the first
parent, including the target. Class-balancing methods count classes over the
whole training split and draw parents from the rows selected by ``where``.

Not included: gap interpolation (it needs rows that process() excluded,
which augment() never sees).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._core import SetContext, Table, draw, method, normal, uniform

_BALANCE = ("balance", "target_counts", "class_column")


def _columns(table: Table, columns: Sequence[str]) -> list[str]:
    """Validate ``columns``: existing names, never the target."""
    if isinstance(columns, str) or not columns:
        raise ValueError("columns must be a non-empty list of column names.")
    cols = list(columns)
    for column in cols:
        if column not in table.columns:
            raise ValueError(f"Unknown column {column!r}.")
        if column == table.target:
            raise ValueError(f"Column {column!r} is the target; never perturb it.")
    return cols


def _per_column(value: Any, column: str, name: str) -> Any:
    """Pick a per-column value from a dict, or use the scalar for every column."""
    if isinstance(value, Mapping):
        if column not in value:
            raise ValueError(f"{name} has no entry for {column!r}.")
        return value[column]
    return value


@method(
    "tabular.additive_noise", "row",
    parameters=("columns", "std", "clip"), required=("columns", "std"),
)
def additive_noise(table, row, rng, columns, std, clip=None):
    """Zero-mean Gaussian noise in column units (justify ``std`` by measurement uncertainty)."""
    realized = {}
    for column in _columns(table, columns):
        sigma = draw(rng, _per_column(std, column, "std"), f"std[{column}]")
        if sigma <= 0:
            raise ValueError(f"std for {column!r} must be positive.")
        value = table.number(row, column) + normal(rng, sigma)
        if clip and column in clip:
            low, high = clip[column]
            value = min(max(value, float(low)), float(high))
        table.set_number(row, column, value)
        realized[column] = {"std": sigma}
    return realized


@method(
    "tabular.multiplicative_noise", "row",
    parameters=("columns", "sigma"), required=("columns", "sigma"),
)
def multiplicative_noise(table, row, rng, columns, sigma):
    """Multiply by ``exp(N(0, sigma))``: proportional variation, sign preserved."""
    realized = {}
    for column in _columns(table, columns):
        spread = draw(rng, _per_column(sigma, column, "sigma"), f"sigma[{column}]")
        if not 0 < spread <= 1:
            raise ValueError(f"sigma for {column!r} must be in (0, 1].")
        factor = float(np.exp(normal(rng, spread)))
        table.set_number(row, column, table.number(row, column) * factor)
        realized[column] = {"factor": factor}
    return realized


def _deficits(table: Table, sources, class_column, balance, target_counts) -> list[tuple[str, list[int], int]]:
    """Rows to add per class: (class, candidate parents, count) from ``balance`` or ``target_counts``."""
    column = class_column or table.target
    if column is None:
        raise ValueError("Pass class_column= or create the Augmenter with target=.")
    counts: dict[str, int] = {}
    for row in table.rows:
        counts[str(row[column])] = counts.get(str(row[column]), 0) + 1
    if target_counts:
        wanted = {str(key): int(value) for key, value in target_counts.items()}
        unknown = set(wanted) - set(counts)
        if unknown:
            raise ValueError(f"target_counts names unknown classes {sorted(unknown)}.")
    elif balance:
        top = max(counts.values())
        wanted = {key: top for key in counts}
    else:
        raise ValueError("Pass balance=True or target_counts={class: total}.")
    plan = []
    for label in sorted(wanted):
        missing = wanted[label] - counts[label]
        if missing < 0:
            raise ValueError(f"Class {label!r} already has {counts[label]} rows (> {wanted[label]}).")
        if missing == 0:
            continue
        parents = [i for i in sources if str(table.rows[i][column]) == label]
        if not parents:
            raise ValueError(f"No selected training rows of class {label!r} to augment from.")
        plan.append((label, parents, missing))
    return plan


@method("tabular.random_oversampling", "set", parameters=_BALANCE)
def random_oversampling(ctx, sources, balance=False, target_counts=None, class_column=None):
    """Duplicate random rows of each class until the requested counts are reached."""
    table, seed_for = ctx.table, ctx.seed_for
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        for j in range(missing):
            seed = seed_for(label, j)
            parent = parents[int(np.random.default_rng(seed).integers(len(parents)))]
            out.append((dict(table.rows[parent]), [parent], seed, {"class": label}))
    return out


@method(
    "tabular.smote", "set",
    parameters=("columns", "k_neighbors", *_BALANCE), required=("columns",),
)
def smote(ctx, sources, columns, k_neighbors=5, balance=False, target_counts=None, class_column=None):
    """SMOTE on numeric columns: interpolate between a row and a same-class neighbour."""
    table, seed_for = ctx.table, ctx.seed_for
    from sklearn.neighbors import NearestNeighbors

    cols = _columns(table, columns)
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        if len(parents) < 2:
            raise ValueError(f"SMOTE needs at least 2 rows of class {label!r}.")
        matrix = np.array([[table.number(table.rows[i], c) for c in cols] for i in parents])
        k = min(int(k_neighbors), len(parents) - 1)
        neighbours = NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(matrix)
        _, index = neighbours.kneighbors(matrix)
        for j in range(missing):
            seed = seed_for(label, j)
            rng = np.random.default_rng(seed)
            a = int(rng.integers(len(parents)))
            candidates = [n for n in index[a] if n != a][:k]
            rank = int(rng.integers(len(candidates)))
            b = int(candidates[rank])
            gap = uniform(rng)
            row = dict(table.rows[parents[a]])
            for position, column in enumerate(cols):
                start, end = matrix[a, position], matrix[b, position]
                table.set_number(row, column, start + gap * (end - start))
            out.append((row, [parents[a], parents[b]], seed, {"class": label, "gap": gap, "neighbor_rank": rank}))
    return out


@method(
    "tabular.smoothed_bootstrap", "set",
    parameters=("columns", "bandwidth", *_BALANCE), required=("columns", "bandwidth"),
)
def smoothed_bootstrap(ctx, sources, columns, bandwidth, balance=False, target_counts=None, class_column=None):
    """Resample a same-class row and add noise of ``bandwidth`` x the class std per column."""
    table, seed_for = ctx.table, ctx.seed_for
    cols = _columns(table, columns)
    width = float(bandwidth)
    if not 0 < width <= 1:
        raise ValueError("bandwidth must be in (0, 1].")
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        matrix = np.array([[table.number(table.rows[i], c) for c in cols] for i in parents])
        stds = matrix.std(axis=0)
        for j in range(missing):
            seed = seed_for(label, j)
            rng = np.random.default_rng(seed)
            a = int(rng.integers(len(parents)))
            row = dict(table.rows[parents[a]])
            for position, column in enumerate(cols):
                value = matrix[a, position] + normal(rng, float(width * stds[position]))
                table.set_number(row, column, value)
            out.append((row, [parents[a]], seed, {"class": label, "bandwidth": width}))
    return out


@method(
    "tabular.temporal_interpolation", "set",
    parameters=("group_column", "time_column", "columns", "points"),
    required=("group_column", "time_column", "columns"),
)
def temporal_interpolation(ctx, sources, group_column, time_column, columns, points=1):
    """Linear interpolation between consecutive rows of one group with the same target.

    ``time_column`` must be numeric. ``points`` evenly spaced rows per pair.
    """
    table, seed_for = ctx.table, ctx.seed_for
    cols = _columns(table, columns)
    for column in (group_column, time_column):
        if column not in table.columns:
            raise ValueError(f"Unknown column {column!r}.")
    count = int(points)
    if not 1 <= count <= 10:
        raise ValueError("points must be in [1, 10].")
    ordered = sorted(
        sources,
        key=lambda i: (str(table.rows[i][group_column]), table.number(table.rows[i], time_column), i),
    )
    out = []
    for a, b in zip(ordered, ordered[1:]):
        row_a, row_b = table.rows[a], table.rows[b]
        if str(row_a[group_column]) != str(row_b[group_column]):
            continue
        if table.target and str(row_a[table.target]) != str(row_b[table.target]):
            continue
        if table.number(row_b, time_column) <= table.number(row_a, time_column):
            continue
        for p in range(1, count + 1):
            fraction = p / (count + 1)
            row = dict(row_a)
            for column in (time_column, *cols):
                start, end = table.number(row_a, column), table.number(row_b, column)
                table.set_number(row, column, start + fraction * (end - start))
            out.append((row, [a, b], seed_for(a, b, p), {"fraction": fraction}))
    if not out:
        raise ValueError("No consecutive same-group, same-target row pairs to interpolate.")
    return out


# -- neighbourhood-based oversamplers ------------------------------------------------


def _matrix(table: Table, indices: Sequence[int], cols: Sequence[str]) -> np.ndarray:
    """Numeric matrix of the given rows and columns."""
    return np.array([[table.number(table.rows[i], c) for c in cols] for i in indices], dtype=float)


def _neighbours(distances: np.ndarray, k: int) -> np.ndarray:
    """k nearest other rows per row; ties keep row order (stable sort)."""
    order = np.argsort(distances, axis=1, kind="stable")
    rows = []
    for i, ranked in enumerate(order):
        rows.append([int(j) for j in ranked if j != i][:k])
    return np.array(rows, dtype=int)


def _squared_distances(matrix: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances between the rows of a matrix."""
    diff = matrix[:, None, :] - matrix[None, :, :]
    return np.einsum("ijk,ijk->ij", diff, diff)


def _class_column(table: Table, class_column: str | None) -> str:
    """The column that defines classes (``class_column`` or the Augmenter target)."""
    column = class_column or table.target
    if column is None:
        raise ValueError("Pass class_column= or create the Augmenter with target=.")
    return column


def _interpolated(table, parent_row, a_values, b_values, cols, gap) -> dict:
    """Copy of a parent row with ``cols`` interpolated towards a neighbour by ``gap``."""
    row = dict(parent_row)
    for position, column in enumerate(cols):
        start, end = a_values[position], b_values[position]
        table.set_number(row, column, start + gap * (end - start))
    return row


def _other_class_share(table, cols, column, label, parents, k) -> dict[int, float]:
    """Share of other-class rows among each parent's k nearest rows of the whole training split."""
    everyone = list(range(len(table.rows)))
    matrix = _matrix(table, everyone, cols)
    k = min(k, len(everyone) - 1)
    if k < 1:
        raise ValueError("Too few training rows for a neighbourhood.")
    neighbours = _neighbours(_cross(matrix, parents), k)
    return {
        p: sum(str(table.rows[q][column]) != label for q in neighbours[i]) / k
        for i, p in enumerate(parents)
    }


def _cross(matrix: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    """Distances from each parent to every row; a parent's own row is excluded via +inf."""
    diff = matrix[list(parents)][:, None, :] - matrix[None, :, :]
    distances = np.einsum("ijk,ijk->ij", diff, diff)
    for i, p in enumerate(parents):
        distances[i, p] = np.inf
    return distances


@method(
    "tabular.borderline_smote", "set",
    parameters=("columns", "k_neighbors", "m_neighbors", *_BALANCE), required=("columns",),
)
def borderline_smote(ctx, sources, columns, k_neighbors=5, m_neighbors=10, balance=False, target_counts=None, class_column=None):
    """Borderline-SMOTE-1: SMOTE from rows whose m-neighbourhood is mostly, not only, other classes."""
    table, seed_for = ctx.table, ctx.seed_for
    cols = _columns(table, columns)
    column = _class_column(table, class_column)
    m = int(m_neighbors)
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        share = _other_class_share(table, cols, column, label, parents, m)
        danger = [p for p in parents if 0.5 <= share[p] < 1.0]
        if not danger:
            raise ValueError(
                f"Class {label!r} has no borderline rows (m_neighbors={m}); use tabular.smote instead."
            )
        if len(parents) < 2:
            raise ValueError(f"Borderline-SMOTE needs at least 2 rows of class {label!r}.")
        matrix = _matrix(table, parents, cols)
        k = min(int(k_neighbors), len(parents) - 1)
        neighbours = _neighbours(_squared_distances(matrix), k)
        position = {p: i for i, p in enumerate(parents)}
        for j in range(missing):
            seed = seed_for(label, j)
            rng = np.random.default_rng(seed)
            a = position[danger[int(rng.integers(len(danger)))]]
            rank = int(rng.integers(k))
            b = int(neighbours[a][rank])
            gap = uniform(rng)
            row = _interpolated(table, table.rows[parents[a]], matrix[a], matrix[b], cols, gap)
            out.append((row, [parents[a], parents[b]], seed, {
                "class": label, "gap": gap, "neighbor_rank": rank, "other_class_share": share[parents[a]],
            }))
    return out


def _largest_remainder(total: int, weights: Sequence[float]) -> list[int]:
    """Split ``total`` into integer counts proportional to ``weights`` (deterministic)."""
    raw = [total * w / sum(weights) for w in weights]
    counts = [int(np.floor(value)) for value in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


@method(
    "tabular.adasyn", "set",
    parameters=("columns", "k_neighbors", *_BALANCE), required=("columns",),
)
def adasyn(ctx, sources, columns, k_neighbors=5, balance=False, target_counts=None, class_column=None):
    """ADASYN: more synthetic rows for parents with more other-class neighbours."""
    table, seed_for = ctx.table, ctx.seed_for
    cols = _columns(table, columns)
    column = _class_column(table, class_column)
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        share = _other_class_share(table, cols, column, label, parents, int(k_neighbors))
        weights = [share[p] for p in parents]
        if sum(weights) == 0:
            raise ValueError(f"Class {label!r} has no other-class neighbours; ADASYN is undefined, use smote.")
        if len(parents) < 2:
            raise ValueError(f"ADASYN needs at least 2 rows of class {label!r}.")
        allocation = _largest_remainder(missing, weights)
        matrix = _matrix(table, parents, cols)
        k = min(int(k_neighbors), len(parents) - 1)
        neighbours = _neighbours(_squared_distances(matrix), k)
        for a, count in enumerate(allocation):
            for v in range(count):
                seed = seed_for(label, parents[a], v)
                rng = np.random.default_rng(seed)
                rank = int(rng.integers(k))
                b = int(neighbours[a][rank])
                gap = uniform(rng)
                row = _interpolated(table, table.rows[parents[a]], matrix[a], matrix[b], cols, gap)
                out.append((row, [parents[a], parents[b]], seed, {
                    "class": label, "gap": gap, "neighbor_rank": rank, "weight": weights[a],
                }))
    return out


def _categorical(table: Table, categorical_columns: Sequence[str]) -> list[str]:
    """Validate ``categorical_columns``: existing names, never the target."""
    if isinstance(categorical_columns, str) or not categorical_columns:
        raise ValueError("categorical_columns must be a non-empty list.")
    cats = list(categorical_columns)
    for column in cats:
        if column not in table.columns:
            raise ValueError(f"Unknown column {column!r}.")
        if column == table.target:
            raise ValueError(f"Column {column!r} is the target; never resample it.")
    return cats


def _mode(table: Table, indices: Sequence[int], column: str) -> Any:
    """Most frequent value; ties go to the smallest text value."""
    counts: dict[str, list] = {}
    for i in indices:
        value = table.rows[i][column]
        entry = counts.setdefault(str(value), [0, value])
        entry[0] += 1
    key = min(counts, key=lambda text: (-counts[text][0], text))
    return counts[key][1]


@method(
    "tabular.smotenc", "set",
    parameters=("columns", "categorical_columns", "k_neighbors", *_BALANCE),
    required=("columns", "categorical_columns"),
)
def smotenc(ctx, sources, columns, categorical_columns, k_neighbors=5, balance=False, target_counts=None, class_column=None):
    """SMOTE-NC: interpolate continuous columns; categories = mode of the neighbourhood.

    Distance: squared Euclidean on continuous columns plus, per differing
    category, the squared median of the class's continuous standard deviations.
    """
    table, seed_for = ctx.table, ctx.seed_for
    cols = _columns(table, columns)
    cats = _categorical(table, categorical_columns)
    if set(cols) & set(cats):
        raise ValueError("columns and categorical_columns must not overlap.")
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        if len(parents) < 2:
            raise ValueError(f"SMOTE-NC needs at least 2 rows of class {label!r}.")
        matrix = _matrix(table, parents, cols)
        penalty = float(np.median(matrix.std(axis=0))) ** 2
        codes = np.array([[str(table.rows[p][c]) for c in cats] for p in parents])
        mismatches = (codes[:, None, :] != codes[None, :, :]).sum(axis=2)
        k = min(int(k_neighbors), len(parents) - 1)
        neighbours = _neighbours(_squared_distances(matrix) + penalty * mismatches, k)
        for j in range(missing):
            seed = seed_for(label, j)
            rng = np.random.default_rng(seed)
            a = int(rng.integers(len(parents)))
            rank = int(rng.integers(k))
            b = int(neighbours[a][rank])
            gap = uniform(rng)
            row = _interpolated(table, table.rows[parents[a]], matrix[a], matrix[b], cols, gap)
            group = [parents[n] for n in neighbours[a]]
            for column in cats:
                row[column] = _mode(table, group, column)
            out.append((row, [parents[a], parents[b]], seed, {
                "class": label, "gap": gap, "neighbor_rank": rank, "category_penalty": penalty,
            }))
    return out


@method(
    "tabular.smoten", "set",
    parameters=("categorical_columns", "k_neighbors", *_BALANCE), required=("categorical_columns",),
)
def smoten(ctx, sources, categorical_columns, k_neighbors=5, balance=False, target_counts=None, class_column=None):
    """SMOTE-N for all-categorical inputs: Hamming neighbours, categories = mode of the neighbourhood."""
    table, seed_for = ctx.table, ctx.seed_for
    cats = _categorical(table, categorical_columns)
    out = []
    for label, parents, missing in _deficits(table, sources, class_column, balance, target_counts):
        if len(parents) < 2:
            raise ValueError(f"SMOTE-N needs at least 2 rows of class {label!r}.")
        codes = np.array([[str(table.rows[p][c]) for c in cats] for p in parents])
        distances = (codes[:, None, :] != codes[None, :, :]).sum(axis=2).astype(float)
        k = min(int(k_neighbors), len(parents) - 1)
        neighbours = _neighbours(distances, k)
        for j in range(missing):
            seed = seed_for(label, j)
            rng = np.random.default_rng(seed)
            a = int(rng.integers(len(parents)))
            group = [parents[a], *(parents[n] for n in neighbours[a])]
            row = dict(table.rows[parents[a]])
            for column in cats:
                row[column] = _mode(table, group, column)
            out.append((row, group, seed, {"class": label, "metric": "hamming"}))
    return out
