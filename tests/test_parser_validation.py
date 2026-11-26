import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd

from agentic_data_engineer.parser_validation import (
    test_parser_interface as validate_parser_interface,
    test_deterministic_splits,
)


def classification_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "row_id": pd.Series([1, 2, 3, 4], dtype="int64"),
            "group_id": pd.Series([10, 10, 11, 11], dtype="int64"),
            "feature": pd.Series([0.1, 0.2, 0.3, 0.4], dtype="float64"),
            "target": pd.Series([0, 1, 0, 1], dtype="int64"),
        }
    )
    test = pd.DataFrame(
        {
            "row_id": pd.Series([5, 6], dtype="int64"),
            "group_id": pd.Series([12, 12], dtype="int64"),
            "feature": pd.Series([0.5, 0.6], dtype="float64"),
            "target": pd.Series([0, 1], dtype="int64"),
        }
    )
    return train, test



class ParserInterfaceTests(unittest.TestCase):
    def check_parser(self, source):
        with tempfile.TemporaryDirectory() as directory:
            parser_path = Path(directory) / "parser.py"
            parser_path.write_text(textwrap.dedent(source))
            validate_parser_interface(parser_path, directory, "label")

    # This fixture also checks that postponed annotations are accepted.
    valid_parser = """\
        from __future__ import annotations
        import pandas as pd

        def parse(data_dir: str, target_col: str) -> pd.DataFrame:
            return pd.DataFrame({target_col: [0, 1, 0, 1]})

        def split(df, target_col):
            return df.iloc[:2].copy(), df.iloc[2:].copy()
    """

    def test_valid_parser_passes(self):
        self.check_parser(self.valid_parser)

    def test_missing_functions_fail(self):
        for name in ("parse", "split"):
            with self.subTest(function=name):
                source = self.valid_parser.replace(f"def {name}(", f"def unused_{name}(")
                with self.assertRaisesRegex(ValueError, f"must define a {name}"):
                    self.check_parser(source)

    def test_wrong_parse_signature_fails(self):
        for signature in (
            "data_dir: str",
            "data_dir: str, target_col: str, extra=None",
            "data_dir: str, *, target_col: str",
        ):
            with self.subTest(signature=signature):
                source = self.valid_parser.replace("data_dir: str, target_col: str", signature)
                with self.assertRaisesRegex(ValueError, "Expected parse"):
                    self.check_parser(source)

    def test_wrong_parse_annotations_fail(self):
        for old, new in (("data_dir: str", "data_dir: int"),
                         ("target_col: str", "target_col"),
                         ("-> pd.DataFrame", "-> list")):
            with self.subTest(annotation=new):
                with self.assertRaisesRegex(ValueError, "Expected parse"):
                    self.check_parser(self.valid_parser.replace(old, new))

    def test_parse_must_return_dataframe(self):
        source = self.valid_parser.replace(
            "return pd.DataFrame({target_col: [0, 1, 0, 1]})", "return [0, 1]"
        )
        with self.assertRaisesRegex(ValueError, "parse.*must return"):
            self.check_parser(source)

    def test_split_must_accept_dataframe_and_target(self):
        source = self.valid_parser.replace("def split(df, target_col)", "def split(df)")
        with self.assertRaisesRegex(ValueError, "split.*must accept"):
            self.check_parser(source)

    def test_split_must_return_two_dataframes(self):
        for result in ("df", "(df,)", "(df, df, df)", "(df, None)"):
            with self.subTest(result=result):
                source = self.valid_parser.replace(
                    "return df.iloc[:2].copy(), df.iloc[2:].copy()", f"return {result}"
                )
                with self.assertRaisesRegex(ValueError, "split.*must return"):
                    self.check_parser(source)



class ParserDeterminismTests(unittest.TestCase):
    def test_determinism_checks_row_order(self):
        train, test = classification_splits()
        changed_train = train.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "different splits"):
            test_deterministic_splits(train, test, changed_train, test.copy())



if __name__ == "__main__":
    unittest.main()
