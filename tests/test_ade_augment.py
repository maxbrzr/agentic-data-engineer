import csv
import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ade_augment import AUDIT_COLUMNS, Augmenter, audio, image, tabular


def _image_split(root: Path) -> Path:
    split = root / "processed"
    (split / "train" / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, label in enumerate(["ok", "ok", "scratch"]):
        name = f"train/images/img{i}.png"
        pixels = rng.integers(0, 255, size=(16, 20, 3), dtype=np.uint8)
        Image.fromarray(pixels, "RGB").save(split / name)
        rows.append({"image_file_name": name, "label": label, "id": f"00{i}"})
    pd.DataFrame(rows).to_csv(split / "train.csv", index=False)
    pd.DataFrame(rows[:1]).to_csv(split / "test.csv", index=False)
    return split


def _wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(samples.astype("<i2").tobytes())


def _tabular_split(root: Path, fmt: str = "csv") -> Path:
    split = root / "processed"
    split.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "machine": ["a", "a", "a", "b", "b", "b"],
            "t": [0, 1, 2, 0, 1, 2],
            "temp": [20.5, 21.0, 21.5, 30.0, 30.5, 31.25],
            "count": [3, 4, 5, 6, 7, 8],
            "failure": [0, 0, 0, 0, 1, 1],
        }
    )
    if fmt == "csv":
        frame.to_csv(split / "train.csv", index=False)
    else:
        frame.to_parquet(split / "train.parquet", index=False)
    return split


def _image_augment(split: Path) -> None:
    aug = Augmenter(split, seed=7, target="label")
    aug.apply(image.horizontal_flip)
    aug.apply(image.brightness, copies=2, where={"label": "scratch"}, factor=[0.7, 1.3])
    aug.apply(image.gaussian_noise, std=0.05)
    aug.apply(image.rotation, max_degrees=10)
    aug.apply(image.gaussian_blur, radius=[0.5, 1.5])
    aug.write()


def _snapshot(split: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(split)): path.read_bytes()
        for path in sorted(split.rglob("*"))
        if path.is_file()
    }


class ImageAugmentationTests(unittest.TestCase):
    def test_outputs_are_byte_identical_across_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            first = _image_split(Path(temp) / "one")
            second = Path(temp) / "two" / "processed"
            shutil.copytree(first, second)
            original = _snapshot(first)

            _image_augment(first)
            _image_augment(second)
            _image_augment(second)  # a rerun replaces, it does not accumulate

            self.assertEqual(_snapshot(first), _snapshot(second))
            after = _snapshot(first)
            for name, content in original.items():
                self.assertEqual(content, after[name], name)

    def test_manifest_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _image_split(Path(temp))
            _image_augment(split)

            raw = (split / "train.csv").read_bytes()
            augmented_raw = (split / "train_augmented.csv").read_bytes()
            self.assertTrue(augmented_raw.startswith(raw))
            augmented = pd.read_csv(split / "train_augmented.csv", dtype=str)
            # 3 flips + 2 brightness + 3 noise + 3 rotations + 3 blurs
            self.assertEqual(3 + 14, len(augmented))
            self.assertEqual("002", augmented.loc[2, "id"])  # original text kept

            with (split / "augmentation.csv").open(encoding="utf-8", newline="") as stream:
                audit = list(csv.DictReader(stream))
            self.assertEqual(list(AUDIT_COLUMNS), list(audit[0]))
            self.assertEqual(14, len(audit))
            for entry in audit:
                variant = augmented.loc[int(entry["row_index"])]
                parent = augmented.loc[json.loads(entry["parent_row_indices"])[0]]
                self.assertEqual(entry["file_name"], variant["image_file_name"])
                self.assertTrue(entry["file_name"].startswith("train/augmented/images/"))
                self.assertEqual(parent["label"], variant["label"])
                self.assertTrue((split / entry["file_name"]).is_file())
            brightness = [e for e in audit if e["technique"] == "image.brightness"]
            self.assertEqual(2, len(brightness))
            factors = {json.loads(e["parameters"])["factor"] for e in brightness}
            self.assertEqual(2, len(factors))

    def test_preview(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _image_split(Path(temp))
            _image_augment(split)
            image.write_preview(split, Path(temp) / "preview.png")
            with Image.open(Path(temp) / "preview.png") as preview:
                self.assertEqual("PNG", preview.format)

    def test_geometric_methods_refuse_annotation_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _image_split(Path(temp))
            frame = pd.read_csv(split / "train.csv")
            frame["mask_path"] = "m.png"
            frame.to_csv(split / "train.csv", index=False)
            aug = Augmenter(split, seed=1, file_column="image_file_name")
            aug.apply(image.brightness, factor=1.2)  # photometric: allowed
            with self.assertRaisesRegex(ValueError, "annotation"):
                aug.apply(image.horizontal_flip)

    def test_rejects_unknown_parameters_and_empty_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _image_split(Path(temp))
            aug = Augmenter(split, seed=1)
            with self.assertRaisesRegex(ValueError, "does not accept"):
                aug.apply(image.brightness, factor=1.1, gamma=2)
            with self.assertRaisesRegex(ValueError, "requires"):
                aug.apply(image.brightness)
            aug.apply(image.horizontal_flip, where={"label": "missing"})
            with self.assertRaisesRegex(ValueError, "selects no training rows"):
                aug.write()
            with self.assertRaisesRegex(TypeError, "takes a method"):
                aug.apply(lambda *a: None)


class AudioAugmentationTests(unittest.TestCase):
    def _split(self, root: Path) -> Path:
        split = root / "processed"
        (split / "train" / "audio").mkdir(parents=True)
        rng = np.random.default_rng(3)
        rows = []
        for i in range(2):
            name = f"train/audio/clip{i}.wav"
            _wav(split / name, (rng.normal(0, 0.1, 800) * 32767).clip(-32768, 32767))
            rows.append({"audio_file_name": name, "label": "normal"})
        np.save(split / "train" / "audio" / "mel.npy", rng.random((8, 20)))
        pd.DataFrame(rows).to_csv(split / "train.csv", index=False)
        return split

    def test_waveform_methods_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            outputs = []
            for name in ("a", "b"):
                split = self._split(Path(temp) / name)
                aug = Augmenter(split, seed=5)
                aug.apply(audio.noise, snr_db=[10, 20])
                aug.apply(audio.gain, db=-3)
                aug.apply(audio.time_shift, max_fraction=0.2)
                aug.write()
                outputs.append(_snapshot(split))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(6, sum(1 for k in outputs[0] if "/augmented/" in k))

    def test_gain_that_would_clip_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            split = self._split(Path(temp))
            aug = Augmenter(split, seed=5)
            aug.apply(audio.gain, db=30)
            with self.assertRaisesRegex(ValueError, "clip"):
                aug.write()

    def test_spectrogram_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            split = Path(temp) / "processed"
            (split / "train").mkdir(parents=True)
            np.save(split / "train" / "m0.npy", np.arange(80, dtype=float).reshape(8, 10))
            pd.DataFrame({"audio_file_name": ["train/m0.npy"], "y": [1]}).to_csv(split / "train.csv", index=False)
            aug = Augmenter(split, seed=2)
            aug.apply(audio.time_mask, max_width=3)
            aug.apply(audio.frequency_mask, max_width=2)
            aug.write()
            masked = np.load(split / "train" / "augmented" / "m0__c0-time_mask-0.npy")
            self.assertEqual((8, 10), masked.shape)
            self.assertFalse(np.array_equal(masked, np.arange(80, dtype=float).reshape(8, 10)))


class TabularAugmentationTests(unittest.TestCase):
    def _run(self, split: Path) -> None:
        aug = Augmenter(split, seed=11, target="failure")
        aug.apply(tabular.additive_noise, columns=["temp", "count"], std={"temp": 0.1, "count": 0.5})
        aug.apply(tabular.multiplicative_noise, columns=["temp"], sigma=0.02, where={"machine": "a"})
        aug.apply(tabular.smote, columns=["temp", "count"], k_neighbors=1, target_counts={"1": 4})
        aug.apply(tabular.random_oversampling, balance=True)
        aug.apply(tabular.smoothed_bootstrap, columns=["temp"], bandwidth=0.2, target_counts={"0": 5})
        aug.apply(tabular.temporal_interpolation, group_column="machine", time_column="t", columns=["temp"])
        aug.write()

    def test_csv_is_deterministic_and_keeps_types(self):
        with tempfile.TemporaryDirectory() as temp:
            first = _tabular_split(Path(temp) / "one")
            second = _tabular_split(Path(temp) / "two")
            self._run(first)
            self._run(second)
            self.assertEqual(_snapshot(first), _snapshot(second))

            augmented = pd.read_csv(first / "train_augmented.csv")
            self.assertTrue(pd.api.types.is_integer_dtype(augmented["count"]))
            self.assertTrue(pd.api.types.is_integer_dtype(augmented["failure"]))
            with (first / "augmentation.csv").open(encoding="utf-8", newline="") as stream:
                audit = list(csv.DictReader(stream))
            for entry in audit:
                row = augmented.loc[int(entry["row_index"])]
                for parent in json.loads(entry["parent_row_indices"]):
                    self.assertLess(parent, 6)
                    if entry["technique"] != "tabular.temporal_interpolation":
                        self.assertEqual(augmented.loc[parent, "failure"], row["failure"])
            smote = [e for e in audit if e["technique"] == "tabular.smote"]
            self.assertEqual(2, len(smote))  # class 1: 2 -> 4

    def test_parquet_keeps_dtypes(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _tabular_split(Path(temp), fmt="parquet")
            original = pd.read_parquet(split / "train.parquet")
            self._run(split)
            augmented = pd.read_parquet(split / "train_augmented.parquet")
            self.assertEqual(original.dtypes.to_dict(), augmented.dtypes.to_dict())
            pd.testing.assert_frame_equal(original, augmented.iloc[: len(original)])

    def test_target_cannot_be_perturbed(self):
        with tempfile.TemporaryDirectory() as temp:
            split = _tabular_split(Path(temp))
            aug = Augmenter(split, seed=1, target="failure")
            aug.apply(tabular.additive_noise, columns=["failure"], std=1)
            with self.assertRaisesRegex(ValueError, "target"):
                aug.write()


if __name__ == "__main__":
    unittest.main()


class ExtendedMethodTests(unittest.TestCase):
    def _audio_split(self, root: Path) -> Path:
        split = root / "processed"
        (split / "train" / "audio").mkdir(parents=True)
        rows = []
        t = np.arange(8000) / 8000
        for i, label in enumerate(["a", "a", "b", "b"]):
            name = f"train/audio/c{i}.wav"
            tone = 0.3 * np.sin(2 * np.pi * (220 + 40 * i) * t)
            _wav(split / name, tone * 32767)
            np.save(split / "train" / "audio" / f"m{i}.npy", np.random.default_rng(i).random((16, 40)))
            rows.append({"audio_file_name": name, "label": label})
        pd.DataFrame(rows).to_csv(split / "train.csv", index=False)
        return split

    def _run_audio(self, split: Path) -> None:
        aug = Augmenter(split, seed=21, target="label")
        aug.apply(audio.pitch_shift, semitones=[-2, 2])
        aug.apply(audio.time_stretch, rate=[0.9, 1.1])
        aug.apply(audio.reverb, rt60=0.3, wet=0.4)
        aug.apply(audio.waveform_mixup, weight=[0.6, 0.8], per_source=2)
        aug.write()

    def test_spectral_audio_methods_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            first = self._audio_split(Path(temp) / "one")
            second = self._audio_split(Path(temp) / "two")
            self._run_audio(first)
            self._run_audio(second)
            self.assertEqual(_snapshot(first), _snapshot(second))
            with (first / "augmentation.csv").open(encoding="utf-8", newline="") as stream:
                audit = list(csv.DictReader(stream))
            techniques = [e["technique"] for e in audit]
            self.assertEqual(4, techniques.count("audio.pitch_shift"))
            self.assertEqual(8, techniques.count("audio.waveform_mixup"))
            augmented = pd.read_csv(first / "train_augmented.csv")
            for entry in audit:
                parents = json.loads(entry["parent_row_indices"])
                labels = {augmented.loc[p, "label"] for p in parents}
                self.assertEqual({augmented.loc[int(entry["row_index"]), "label"]}, labels)
            # pitch shift keeps the duration; stretching changes it
            with wave.open(str(first / audit[0]["file_name"])) as stream:
                self.assertEqual(8000, stream.getnframes())
            stretched = next(e for e in audit if e["technique"] == "audio.time_stretch")
            with wave.open(str(first / stretched["file_name"])) as stream:
                rate = json.loads(stretched["parameters"])["rate"]
                self.assertEqual(round(8000 / rate), stream.getnframes())

    def test_spectrogram_mixup_and_time_warp(self):
        with tempfile.TemporaryDirectory() as temp:
            split = self._audio_split(Path(temp))
            frame = pd.read_csv(split / "train.csv")
            frame["audio_file_name"] = [f"train/audio/m{i}.npy" for i in range(4)]
            frame.to_csv(split / "train.csv", index=False)
            aug = Augmenter(split, seed=3, target="label")
            aug.apply(audio.spectrogram_mixup, weight=0.7)
            aug.apply(audio.time_warp, max_shift=5)
            aug.write()
            augmented = pd.read_csv(split / "train_augmented.csv")
            self.assertEqual(4 + 4 + 4, len(augmented))

    def test_tabular_neighbourhood_oversamplers(self):
        with tempfile.TemporaryDirectory() as temp:
            split = Path(temp) / "processed"
            split.mkdir()
            rng = np.random.default_rng(0)
            n = 40
            frame = pd.DataFrame({
                "x1": rng.normal(0, 1, n).round(4),
                "x2": rng.normal(0, 1, n).round(4),
                "site": rng.choice(["north", "south", "east"], n),
                "kind": rng.choice(["p", "q"], n),
                "y": [1 if i % 5 == 0 else 0 for i in range(n)],
            })
            frame.loc[frame["y"] == 1, "x1"] += 0.8  # overlapping classes
            frame.to_csv(split / "train.csv", index=False)
            outputs = []
            for _ in range(2):
                aug = Augmenter(split, seed=8, target="y")
                aug.apply(tabular.borderline_smote, columns=["x1", "x2"], k_neighbors=3, m_neighbors=6, target_counts={"1": 14})
                aug.apply(tabular.adasyn, columns=["x1", "x2"], k_neighbors=3, target_counts={"1": 16})
                aug.apply(tabular.smotenc, columns=["x1", "x2"], categorical_columns=["site", "kind"], k_neighbors=3, target_counts={"1": 12})
                aug.apply(tabular.smoten, categorical_columns=["site", "kind"], k_neighbors=3, target_counts={"1": 10})
                aug.write()
                outputs.append(_snapshot(split))
            self.assertEqual(outputs[0], outputs[1])
            augmented = pd.read_csv(split / "train_augmented.csv")
            self.assertEqual(n + 6 + 8 + 4 + 2, len(augmented))
            self.assertTrue(set(augmented["site"]) <= {"north", "south", "east"})
            self.assertTrue((augmented.iloc[n:]["y"] == 1).all())
