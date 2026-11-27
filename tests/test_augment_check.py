import tempfile
import unittest
from pathlib import Path

from agentic_data_engineer.augment_check import check_augment_script

VALID = '''"""Augment the training split."""
from pathlib import Path

from ade_augment import Augmenter, image

SEED = 42


def augment(split_dir: Path) -> None:
    """Flip and brighten."""
    aug = Augmenter(split_dir, seed=SEED, target="label")
    aug.apply(image.horizontal_flip, where={"label": ["a", "b"]})
    aug.apply(image.brightness, copies=2, factor=[0.8, -1.2])
    aug.write()
'''


class AugmentCheckTests(unittest.TestCase):
    def check(self, source: str) -> list[str]:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "augment.py"
            path.write_text(source, encoding="utf-8")
            return check_augment_script(path)

    def test_valid_script(self):
        self.assertEqual([], self.check(VALID))

    def test_rejections(self):
        cases = {
            "other import": VALID.replace("from pathlib import Path", "import os"),
            "loop": VALID.replace(
                "    aug.write()", "    for k in range(2):\n        aug.apply(image.vertical_flip)\n    aug.write()"
            ),
            "computed argument": VALID.replace("seed=SEED", "seed=SEED + 1"),
            "private method": VALID.replace("image.horizontal_flip", "image._load"),
            "apply after write": VALID.replace(
                "    aug.write()", "    aug.write()\n    aug.apply(image.vertical_flip)"
            ),
            "no write": VALID.replace("    aug.write()\n", ""),
            "lowercase global": VALID.replace("SEED = 42", "seed = 42"),
            "extra function": VALID + "\n\ndef helper():\n    pass\n",
            "file access": VALID.replace(
                "    aug.write()", "    open('x', 'w')\n    aug.write()"
            ),
            "missing augment": "from ade_augment import Augmenter\n",
            "wrong signature": VALID.replace("def augment(split_dir: Path)", "def augment(split_dir, extra)"),
        }
        for name, source in cases.items():
            with self.subTest(name):
                self.assertNotEqual([], self.check(source))


if __name__ == "__main__":
    unittest.main()
