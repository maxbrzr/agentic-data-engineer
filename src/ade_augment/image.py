"""Image augmentation methods (classification only: no annotation transforms).

Parameters given as ``[low, high]`` are sampled per variant; a scalar is used
as is. The realized values are recorded in ``augmentation.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ._core import AUDIT_NAME, draw, method, stable_float, uniform

_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}
_SUFFIXES = tuple(_FORMATS)
_MODES = ("L", "RGB", "RGBA")
MAX_ROTATION_DEGREES = 30.0


def _load(path: Path) -> Image.Image:
    """Open an image in a supported mode (L, RGB, RGBA) and return a copy."""
    with Image.open(path) as image:
        image.load()
        if image.mode not in _MODES:
            raise ValueError(f"Unsupported image mode {image.mode!r} in {path.name}; supported: {_MODES}.")
        return image.copy()


def _save(image: Image.Image, path: Path) -> None:
    """Save in the source format with fixed encoder settings (reproducible bytes)."""
    fmt = _FORMATS[path.suffix.lower()]
    if fmt == "PNG":
        image.save(path, format="PNG", optimize=False, compress_level=6)
    elif fmt == "JPEG":
        image.save(path, format="JPEG", quality=95, subsampling=0)
    else:
        image.save(path, format=fmt)


def _on_color(image: Image.Image, transform) -> Image.Image:
    """Apply ``transform`` to the color channels; alpha stays unchanged."""
    if image.mode != "RGBA":
        return transform(image)
    rgb = transform(image.convert("RGB"))
    rgb.putalpha(image.getchannel("A"))
    return rgb


@method("image.horizontal_flip", "file", suffixes=_SUFFIXES, geometric=True)
def horizontal_flip(src, dst, rng):
    """Mirror left/right."""
    _save(_load(src).transpose(Image.Transpose.FLIP_LEFT_RIGHT), dst)
    return {}


@method("image.vertical_flip", "file", suffixes=_SUFFIXES, geometric=True)
def vertical_flip(src, dst, rng):
    """Mirror top/bottom."""
    _save(_load(src).transpose(Image.Transpose.FLIP_TOP_BOTTOM), dst)
    return {}


@method("image.brightness", "file", parameters=("factor",), required=("factor",), suffixes=_SUFFIXES)
def brightness(src, dst, rng, factor):
    """Scale brightness by ``factor`` (1 = unchanged); alpha is kept."""
    value = draw(rng, factor, "factor")
    if value <= 0:
        raise ValueError("brightness factor must be positive.")
    _save(_on_color(_load(src), lambda im: ImageEnhance.Brightness(im).enhance(value)), dst)
    return {"factor": value}


@method("image.contrast", "file", parameters=("factor",), required=("factor",), suffixes=_SUFFIXES)
def contrast(src, dst, rng, factor):
    """Scale contrast by ``factor`` (1 = unchanged); alpha is kept."""
    value = draw(rng, factor, "factor")
    if value <= 0:
        raise ValueError("contrast factor must be positive.")
    _save(_on_color(_load(src), lambda im: ImageEnhance.Contrast(im).enhance(value)), dst)
    return {"factor": value}


@method(
    "image.rotation", "file", parameters=("max_degrees", "fill"), required=("max_degrees",),
    suffixes=_SUFFIXES, geometric=True,
)
def rotation(src, dst, rng, max_degrees, fill=0):
    """Rotate by a random angle in ±``max_degrees`` (≤ 30) on the same canvas, filled with ``fill``."""
    limit = float(max_degrees)
    if not 0 < limit <= MAX_ROTATION_DEGREES:
        raise ValueError(f"max_degrees must be in (0, {MAX_ROTATION_DEGREES}].")
    angle = stable_float(-limit + uniform(rng) * 2.0 * limit)
    image = _load(src)
    fillcolor = fill if image.mode == "L" else (
        tuple([fill] * len(image.getbands())) if isinstance(fill, int) else tuple(fill)
    )
    rotated = image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fillcolor)
    _save(rotated, dst)
    return {"degrees": angle, "fill": fill, "resample": "bilinear"}


@method("image.gaussian_noise", "file", parameters=("std",), required=("std",), suffixes=_SUFFIXES)
def gaussian_noise(src, dst, rng, std):
    """Zero-mean noise; ``std`` is a fraction of the 0-255 intensity range."""
    fraction = draw(rng, std, "std")
    if not 0 < fraction <= 0.5:
        raise ValueError("std must be in (0, 0.5] (fraction of the intensity range).")
    image = _load(src)
    pixels = np.asarray(image, dtype=np.float64)
    channels = 3 if image.mode == "RGBA" else None
    # Rounded so last-bit platform differences cannot change a pixel.
    noise = np.round(rng.normal(0.0, fraction * 255.0, size=pixels.shape), 6)
    if channels is not None:
        noise[..., channels:] = 0.0
    out = np.clip(np.rint(pixels + noise), 0, 255).astype(np.uint8)
    _save(Image.fromarray(out, mode=image.mode), dst)
    return {"std": fraction}


@method("image.gaussian_blur", "file", parameters=("radius",), required=("radius",), suffixes=_SUFFIXES)
def gaussian_blur(src, dst, rng, radius):
    """Gaussian blur with ``radius`` pixels (≤ 10); alpha is kept."""
    value = draw(rng, radius, "radius")
    if not 0 < value <= 10:
        raise ValueError("radius must be in (0, 10].")
    _save(_on_color(_load(src), lambda im: im.filter(ImageFilter.GaussianBlur(value))), dst)
    return {"radius": value}


def write_preview(split_dir: str | Path, path: str | Path, *, max_items: int = 12, thumb: int = 128) -> None:
    """Parent/variant pairs from augmentation.csv as one PNG; every technique first.

    The preview is for human review only; it is not part of the reproduced split.
    """
    split_dir = Path(split_dir)
    with (split_dir / AUDIT_NAME).open(encoding="utf-8", newline="") as stream:
        entries = [row for row in csv.DictReader(stream) if row["file_name"]]
    if not entries:
        raise ValueError("augmentation.csv has no image variants.")
    chosen, seen = [], set()
    for entry in entries:  # one per technique first
        if entry["technique"] not in seen:
            seen.add(entry["technique"])
            chosen.append(entry)
    for entry in entries:
        if len(chosen) >= max_items:
            break
        if entry not in chosen:
            chosen.append(entry)
    chosen = chosen[:max_items]
    sheet = Image.new("RGB", (2 * thumb, thumb * len(chosen)), "white")
    for i, entry in enumerate(chosen):
        parent = json.loads(entry["parent_file_names"])[0]
        for j, name in enumerate((parent, entry["file_name"])):
            with Image.open(split_dir / name) as image:
                tile = image.convert("RGB")
                tile.thumbnail((thumb, thumb))
                sheet.paste(tile, (j * thumb, i * thumb))
    sheet.save(Path(path), format="PNG")
