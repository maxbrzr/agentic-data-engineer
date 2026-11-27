import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from agentic_data_engineer.processor_check import DockerProcessorChecker

ROOT = Path(__file__).resolve().parents[1]

PROCESSOR = """
from pathlib import Path

def process(data_dir, output_dir):
    rows = (Path(data_dir) / "raw.csv").read_text()
    (Path(output_dir) / "train.csv").write_text(rows)
    (Path(output_dir) / "test.csv").write_text(rows.upper())
"""


def _files(folder: Path) -> dict:
    """Package files as the pipeline passes them: name -> file or folder."""
    return {path.name: path for path in folder.iterdir()}


class FakeContainer:
    """Simulates the container by writing processed/ files into the package."""

    def __init__(self, outputs=None, returncode=0):
        self.outputs = outputs if outputs is not None else {"train.csv": "a\n", "test.csv": "A\n"}
        self.returncode = returncode
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        self.dataset_files = sorted(
            str(p.relative_to(kwargs["env"]["DATASET_DIR"]))
            for p in Path(kwargs["env"]["DATASET_DIR"]).rglob("*") if p.is_file()
        )
        processed = Path(kwargs["env"]["OUTPUT_DIR"])
        for name, text in self.outputs.items():
            (processed / name).write_text(text)
        return subprocess.CompletedProcess(command, self.returncode, "out", "boom")


class DockerProcessorCheckerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.package = self.root / "run" / "package"
        self.package.mkdir(parents=True)
        (self.package / "raw.csv").write_text("a\n")
        (self.package / "processor.py").write_text(PROCESSOR)
        self.expected = {}
        for name, text in {"train.csv": "a\n", "test.csv": "A\n"}.items():
            (self.root / "run" / name).write_text(text)
            self.expected[name] = self.root / "run" / name

    def test_runs_isolated_compose_service_and_reports_hashes(self):
        container = FakeContainer()
        result = DockerProcessorChecker(ROOT, command_runner=container).check(_files(self.package), self.expected)

        [(command, kwargs)] = container.calls
        self.assertEqual(
            ["docker", "compose", "-f", "compose.processor.yml", "run", "--rm", "--build", "processor"],
            command,
        )
        self.assertEqual(["processor.py", "raw.csv"], container.dataset_files)
        self.assertEqual(["test.csv", "train.csv"], sorted(result.sha256))
        self.assertIn("pandas==3.0.5", result.runtime)

    def test_image_is_built_only_by_the_first_successful_check(self):
        container = FakeContainer()
        checker = DockerProcessorChecker(ROOT, command_runner=container)
        checker.check(_files(self.package), self.expected)
        checker.check(_files(self.package), self.expected)
        first, second = (command for command, _ in container.calls)
        self.assertIn("--build", first)
        self.assertNotIn("--build", second)
        # The temporary dataset view is removed again.
        self.assertFalse((self.package / ".processor-check").exists())

    def test_raw_files_and_package_are_combined(self):
        raw = self.root / "raw"
        raw.mkdir()
        (raw / "big.wav").write_text("audio")
        (raw / "dcat-ap-metadata.jsonld").write_text("raw record")
        (self.package / "dcat-ap-metadata.jsonld").write_text("draft record")
        container = FakeContainer()
        DockerProcessorChecker(ROOT, command_runner=container).check(
            _files(self.package), self.expected, raw_dir=raw
        )
        self.assertEqual(
            ["big.wav", "dcat-ap-metadata.jsonld", "processor.py", "raw.csv"],
            container.dataset_files,
        )

    def test_rejects_outputs_that_differ(self):
        container = FakeContainer({"train.csv": "a\n", "test.csv": "different\n"})
        with self.assertRaisesRegex(ValueError, "does not reproduce the exported test.csv"):
            DockerProcessorChecker(ROOT, command_runner=container).check(_files(self.package), self.expected)
        self.assertFalse((self.package / ".processor-check").exists())

    def test_rejects_missing_outputs_and_failures(self):
        with self.assertRaisesRegex(ValueError, "did not write test.csv"):
            DockerProcessorChecker(ROOT, command_runner=FakeContainer({"train.csv": "a\n"})).check(
                _files(self.package), self.expected
            )
        with self.assertRaisesRegex(ValueError, "failed when re-run in isolation.*exit 1"):
            DockerProcessorChecker(ROOT, command_runner=FakeContainer(returncode=1)).check(
                _files(self.package), self.expected
            )


@unittest.skipUnless(os.environ.get("ADE_DOCKER_TESTS") == "1", "set ADE_DOCKER_TESTS=1 to run Docker")
class DockerProcessorCheckerIntegrationTests(DockerProcessorCheckerTests):
    """Builds and runs the real processor container."""

    def test_real_container_reproduces_and_detects_changes(self):
        checker = DockerProcessorChecker(ROOT)
        checker.check(_files(self.package), self.expected)

        self.expected["test.csv"].write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            checker.check(_files(self.package), self.expected)


IMAGE_PROCESSOR = """
import shutil
from pathlib import Path

import pandas as pd


def process(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    rows = []
    for path in sorted((data_dir / "raw").glob("*.png")):
        target = Path("train") / "images" / path.name
        (output_dir / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output_dir / target)
        rows.append({"image_file_name": target.as_posix(), "label": path.stem[0]})
    pd.DataFrame(rows).to_csv(output_dir / "train.csv", index=False)
    pd.DataFrame(rows[:1]).to_csv(output_dir / "test.csv", index=False)
"""

AUGMENT = """
from ade_augment import Augmenter, image


def augment(split_dir):
    aug = Augmenter(split_dir, seed=3, target="label")
    aug.apply(image.horizontal_flip)
    aug.apply(image.gaussian_noise, copies=2, std=[0.01, 0.05])
    aug.apply(image.rotation, max_degrees=15)
    aug.write()
"""


@unittest.skipUnless(os.environ.get("ADE_DOCKER_TESTS") == "1", "set ADE_DOCKER_TESTS=1 to run Docker")
class DockerAugmentIntegrationTests(unittest.TestCase):
    """process() + augment() with the vendored library reproduce byte for byte in the container."""

    def test_real_container_reproduces_augmentation(self):
        import importlib.util
        import shutil

        import numpy as np
        from PIL import Image

        import ade_augment

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            package = run / "package"
            (package / "raw").mkdir(parents=True)
            rng = np.random.default_rng(1)
            for name in ("a1", "a2", "b1"):
                pixels = rng.integers(0, 255, size=(12, 12, 3), dtype=np.uint8)
                Image.fromarray(pixels, "RGB").save(package / "raw" / f"{name}.png")
            (package / "processor.py").write_text(IMAGE_PROCESSOR)
            (package / "augment.py").write_text(AUGMENT)
            shutil.copytree(
                Path(ade_augment.__file__).parent, package / "ade_augment",
                ignore=shutil.ignore_patterns("__pycache__"),
            )

            # The agent's exports, produced on the host with the same code.
            def load(path, name):
                spec = importlib.util.spec_from_file_location(path.stem + "_host", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return getattr(module, name)

            load(package / "processor.py", "process")(package, run)
            load(package / "augment.py", "augment")(run)
            names = ("train.csv", "test.csv", "train_augmented.csv", "augmentation.csv")
            expected = {name: run / name for name in names}

            result = DockerProcessorChecker(ROOT).check(_files(package), expected)
            self.assertEqual(sorted(names), sorted(result.sha256))


TABULAR_PROCESSOR = """
from pathlib import Path

import pandas as pd


def process(data_dir, output_dir):
    frame = pd.read_csv(Path(data_dir) / "raw.csv", float_precision="round_trip")
    frame.iloc[:40].to_csv(Path(output_dir) / "train.csv", index=False)
    frame.iloc[40:].to_csv(Path(output_dir) / "test.csv", index=False)
"""

TABULAR_AUGMENT = """
from ade_augment import Augmenter, tabular


def augment(split_dir):
    aug = Augmenter(split_dir, seed=9, target="failure")
    aug.apply(tabular.additive_noise, columns=["temp", "load"], std={"temp": 0.3, "load": 1})
    aug.apply(tabular.multiplicative_noise, columns=["temp"], sigma=[0.01, 0.05])
    aug.apply(tabular.smote, columns=["temp", "load"], balance=True)
    aug.apply(tabular.smoothed_bootstrap, columns=["temp"], bandwidth=0.3, target_counts={"0": 40})
    aug.write()
"""


@unittest.skipUnless(os.environ.get("ADE_DOCKER_TESTS") == "1", "set ADE_DOCKER_TESTS=1 to run Docker")
class DockerTabularAugmentIntegrationTests(unittest.TestCase):
    def test_real_container_reproduces_tabular_augmentation(self):
        import importlib.util
        import shutil

        import numpy as np
        import pandas as pd

        import ade_augment

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            package = run / "package"
            package.mkdir(parents=True)
            rng = np.random.default_rng(4)
            pd.DataFrame({
                "temp": rng.normal(60, 7, 50).round(3),
                "load": rng.integers(10, 90, 50),
                "failure": (rng.random(50) < 0.25).astype(int),
            }).to_csv(package / "raw.csv", index=False)
            (package / "processor.py").write_text(TABULAR_PROCESSOR)
            (package / "augment.py").write_text(TABULAR_AUGMENT)
            shutil.copytree(
                Path(ade_augment.__file__).parent, package / "ade_augment",
                ignore=shutil.ignore_patterns("__pycache__"),
            )

            def load(path, name):
                spec = importlib.util.spec_from_file_location(path.stem + "_host", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return getattr(module, name)

            load(package / "processor.py", "process")(package, run)
            load(package / "augment.py", "augment")(run)
            names = ("train.csv", "test.csv", "train_augmented.csv", "augmentation.csv")
            # As in the pipeline: raw files stay outside the package.
            raw = Path(temporary) / "raw"
            raw.mkdir()
            shutil.move(str(package / "raw.csv"), raw / "raw.csv")
            result = DockerProcessorChecker(ROOT).check(
                _files(package), {n: run / n for n in names}, raw_dir=raw
            )
            self.assertFalse((raw / "processed").exists())
            self.assertEqual(sorted(names), sorted(result.sha256))


AUDIO_PROCESSOR = """
import shutil
from pathlib import Path

import pandas as pd


def process(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    rows = []
    for path in sorted((data_dir / "raw").glob("*.wav")):
        target = Path("train") / "audio" / path.name
        (output_dir / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output_dir / target)
        rows.append({"audio_file_name": target.as_posix(), "label": path.stem[0]})
    pd.DataFrame(rows).to_csv(output_dir / "train.csv", index=False)
    pd.DataFrame(rows[:1]).to_csv(output_dir / "test.csv", index=False)
"""

AUDIO_AUGMENT = """
from ade_augment import Augmenter, audio


def augment(split_dir):
    aug = Augmenter(split_dir, seed=5, target="label")
    aug.apply(audio.pitch_shift, semitones=[-3, 3])
    aug.apply(audio.time_stretch, rate=[0.8, 1.2])
    aug.apply(audio.reverb, rt60=[0.2, 0.6], wet=0.5)
    aug.apply(audio.waveform_mixup, weight=[0.55, 0.85])
    aug.apply(audio.noise, snr_db=20)
    aug.write()
"""


@unittest.skipUnless(os.environ.get("ADE_DOCKER_TESTS") == "1", "set ADE_DOCKER_TESTS=1 to run Docker")
class DockerAudioAugmentIntegrationTests(unittest.TestCase):
    def test_real_container_reproduces_spectral_audio_augmentation(self):
        import importlib.util
        import shutil
        import wave

        import numpy as np

        import ade_augment

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            package = run / "package"
            (package / "raw").mkdir(parents=True)
            rng = np.random.default_rng(7)
            for name in ("a1", "a2", "b1", "b2"):
                t = np.arange(16000) / 16000
                samples = 0.3 * np.sin(2 * np.pi * rng.uniform(150, 600) * t) + rng.normal(0, 0.02, t.size)
                with wave.open(str(package / "raw" / f"{name}.wav"), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(16000)
                    stream.writeframes((samples * 32767).astype("<i2").tobytes())
            (package / "processor.py").write_text(AUDIO_PROCESSOR)
            (package / "augment.py").write_text(AUDIO_AUGMENT)
            shutil.copytree(
                Path(ade_augment.__file__).parent, package / "ade_augment",
                ignore=shutil.ignore_patterns("__pycache__"),
            )

            def load(path, name):
                spec = importlib.util.spec_from_file_location(path.stem + "_host", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return getattr(module, name)

            load(package / "processor.py", "process")(package, run)
            load(package / "augment.py", "augment")(run)
            names = ("train.csv", "test.csv", "train_augmented.csv", "augmentation.csv")
            result = DockerProcessorChecker(ROOT).check(_files(package), {n: run / n for n in names})
            self.assertEqual(sorted(names), sorted(result.sha256))
