"""Tabular and time-series augmentation on numeric columns.

Generated values in integer columns are rounded (half to even) so column types
never change. Columns not listed in ``columns`` are copied from the first
parent, including the target. Class-balancing methods count classes over the
whole training split and draw parents from the rows selected by ``where``.

Not included yet: Borderline-SMOTE, ADASYN, SMOTENC/SMOTEN, gap interpolation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._core import Table, draw, method, normal, uniform

_BALANCE = ("balance", "target_counts", "class_column")


def _columns(table: Table, columns: Sequence[str]) -> list[str]:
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
def random_oversampling(table, sources, seed_for, balance=False, target_counts=None, class_column=None):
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
def smote(table, sources, seed_for, columns, k_neighbors=5, balance=False, target_counts=None, class_column=None):
    """SMOTE on numeric columns: interpolate between a row and a same-class neighbour."""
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
def smoothed_bootstrap(table, sources, seed_for, columns, bandwidth, balance=False, target_counts=None, class_column=None):
    """Resample a same-class row and add noise of ``bandwidth`` x the class std per column."""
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
def temporal_interpolation(table, sources, seed_for, group_column, time_column, columns, points=1):
    """Linear interpolation between consecutive rows of one group with the same target.

    ``time_column`` must be numeric. ``points`` evenly spaced rows per pair.
    """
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
