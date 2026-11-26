"""Checks that execute or compare agent-generated parsers inside the agent sandbox."""

import importlib.util
import inspect
from pathlib import Path
from typing import get_type_hints

import pandas as pd


def test_parser_interface(
    parser_path: str | Path, data_dir: str | Path, target_col: str,
) -> None:
    """Load and execute a parser to check its parse/split interface."""
    spec = importlib.util.spec_from_file_location("dataset_parser", parser_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load parser: {parser_path}")
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)

    for name in ("parse", "split"):
        if not inspect.isfunction(getattr(parser, name, None)):
            raise ValueError(f"Parser must define a {name}() function.")

    # Require the documented parse signature, including resolved annotations.
    parameters = list(inspect.signature(parser.parse).parameters.values())
    if [parameter.name for parameter in parameters] != ["data_dir", "target_col"] or any(
        parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in parameters
    ):
        raise ValueError("Expected parse(data_dir: str, target_col: str) -> pd.DataFrame.")
    try:
        annotations = get_type_hints(parser.parse)
    except (NameError, TypeError) as exc:
        raise ValueError("Cannot resolve parse() annotations.") from exc
    if annotations != {"data_dir": str, "target_col": str, "return": pd.DataFrame}:
        raise ValueError("Expected parse(data_dir: str, target_col: str) -> pd.DataFrame.")

    parsed = parser.parse(str(data_dir), target_col)
    if not isinstance(parsed, pd.DataFrame):
        raise ValueError("parse() must return a pandas DataFrame.")

    # Split parameter names are flexible, but both inputs must be accepted.
    try:
        inspect.signature(parser.split).bind(parsed, target_col)
    except TypeError as exc:
        raise ValueError("split() must accept a DataFrame and target column.") from exc
    result = parser.split(parsed, target_col)
    if not isinstance(result, tuple) or len(result) != 2 or not all(
        isinstance(frame, pd.DataFrame) for frame in result
    ):
        raise ValueError("split() must return (train_df, test_df) as two DataFrames.")


def test_deterministic_splits(
    first_train: pd.DataFrame,
    first_test: pd.DataFrame,
    second_train: pd.DataFrame,
    second_test: pd.DataFrame,
) -> None:
    """Require two runs to produce byte-equivalent logical split tables."""
    try:
        pd.testing.assert_frame_equal(first_train, second_train, check_exact=True)
        pd.testing.assert_frame_equal(first_test, second_test, check_exact=True)
    except AssertionError as exc:
        raise ValueError(
            f"Repeated processing produced different splits: {exc}"
        ) from exc
