"""validate_augmentation against real ade_augment output (library from ../src)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ade_augment import Augmenter, image, tabular  # noqa: E402

from mcp_server.tools import register_tools  # noqa: E402


class _Collector:
    def __init__(self):
        self.tools = {}

    def tool(self):
        def register(function):
            self.tools[function.__name__] = function
            return function
        return register


TOOLS = _Collector()
register_tools(TOOLS)
validate_augmentation = TOOLS.tools["validate_augmentation"]


class ValidateAugmentationToolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        patcher = mock.patch.dict(os.environ, {"MCP_OUTPUT_ROOT": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _images(self):
        (self.run_dir / "train" / "images").mkdir(parents=True)
        (self.run_dir / "test" / "images").mkdir(parents=True)
        rng = np.random.default_rng(0)
        rows = []
        for i, label in enumerate(["a", "a", "b"]):
            name = f"train/images/{i}.png"
            Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(self.run_dir / name)
            rows.append({"image_file_name": name, "label": label})
        Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).save(self.run_dir / "test/images/t.png")
        pd.DataFrame(rows).to_csv(self.run_dir / "train.csv", index=False)
        pd.DataFrame([{"image_file_name": "test/images/t.png", "label": "a"}]).to_csv(
            self.run_dir / "test.csv", index=False
        )
        aug = Augmenter(self.run_dir, seed=1, target="label")
        aug.apply(image.horizontal_flip)
        aug.apply(image.brightness, factor=[0.6, 0.8])
        aug.write()

    def test_image_augmentation_passes(self):
        self._images()
        result = validate_augmentation(str(self.run_dir), "image", ["label"])
        self.assertEqual([], result["problems"])
        self.assertEqual(
            ["preserves_originals", "audit_coverage", "lineage", "targets", "pixels"],
            result["checked"],
        )

    def test_tampered_variant_and_original_are_reported(self):
        self._images()
        variant = next((self.run_dir / "train" / "augmented").rglob("*.png"))
        Image.new("RGB", (8, 8)).save(variant)
        augmented = (self.run_dir / "train_augmented.csv").read_text().replace(",a\n", ",b\n", 1)
        (self.run_dir / "train_augmented.csv").write_text(augmented)

        result = validate_augmentation(str(self.run_dir), "image", ["label"])

        self.assertFalse(result["ok"])
        failed = {problem.split(":")[0] for problem in result["problems"]}
        self.assertLessEqual({"preserves_originals", "lineage"}, failed)

    def test_missing_augmented_split(self):
        self._images()
        (self.run_dir / "train_augmented.csv").unlink()
        result = validate_augmentation(str(self.run_dir), "image", ["label"])
        self.assertFalse(result["ok"])
        self.assertIn("train_augmented.csv is missing", result["problems"][0])

    def test_tabular_augmentation_passes(self):
        frame = pd.DataFrame({"x": [1.5, 2.5, 3.0, 4.25], "n": [1, 2, 3, 4], "y": [0, 0, 1, 1]})
        frame.to_csv(self.run_dir / "train.csv", index=False)
        frame.head(1).to_csv(self.run_dir / "test.csv", index=False)
        aug = Augmenter(self.run_dir, seed=2, target="y")
        aug.apply(tabular.additive_noise, columns=["x", "n"], std=0.1)
        aug.apply(tabular.random_oversampling, target_counts={"1": 4})
        aug.write()

        result = validate_augmentation(str(self.run_dir), "tabular", ["y"])

        self.assertEqual([], result["problems"])
        self.assertEqual([], result["not_checked"])


if __name__ == "__main__":
    unittest.main()
