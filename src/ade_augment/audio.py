"""Audio augmentation: PCM WAV waveforms and ``.npy`` spectrogram matrices.

Pitch shifting and time stretching are not included: they need librosa or
ffmpeg, whose output is not byte-stable across versions.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ._core import draw, method, stable_float

_WAV = (".wav",)
_NPY = (".npy",)
_DTYPES = {1: np.uint8, 2: np.dtype("<i2"), 4: np.dtype("<i4")}


def _read_wav(path: Path):
    with wave.open(str(path), "rb") as stream:
        params = stream.getparams()
        frames = stream.readframes(params.nframes)
    if params.sampwidth not in _DTYPES:
        raise ValueError(f"{path.name}: {8 * params.sampwidth}-bit WAV is not supported (8/16/32-bit PCM).")
    data = np.frombuffer(frames, dtype=_DTYPES[params.sampwidth]).reshape(-1, params.nchannels)
    if params.sampwidth == 1:
        signal = (data.astype(np.float64) - 128.0) / 128.0
    else:
        signal = data.astype(np.float64) / float(2 ** (8 * params.sampwidth - 1))
    return signal, params


def _write_wav(path: Path, signal: np.ndarray, params) -> int:
    """Write ``signal`` in [-1, 1); returns the number of clipped samples."""
    width = params.sampwidth
    if width == 1:
        scaled = np.rint(signal * 128.0 + 128.0)
        low, high = 0, 255
    else:
        full = float(2 ** (8 * width - 1))
        scaled = np.rint(signal * full)
        low, high = -full, full - 1
    clipped = int(np.count_nonzero((scaled < low) | (scaled > high)))
    data = np.clip(scaled, low, high).astype(_DTYPES[width])
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(params.nchannels)
        stream.setsampwidth(width)
        stream.setframerate(params.framerate)
        stream.writeframes(data.tobytes())
    return clipped


@method("audio.noise", "file", parameters=("snr_db",), required=("snr_db",), suffixes=_WAV)
def noise(src, dst, rng, snr_db):
    """Gaussian noise at a signal-to-noise ratio relative to the signal RMS."""
    snr = draw(rng, snr_db, "snr_db")
    signal, params = _read_wav(src)
    rms = stable_float(np.sqrt(np.mean(signal ** 2)))
    if rms == 0.0:
        raise ValueError(f"{src.name} is silent; SNR-based noise is undefined.")
    std = stable_float(rms / (10.0 ** (snr / 20.0)))
    noise = np.round(rng.normal(0.0, std, size=signal.shape), 9)
    clipped = _write_wav(dst, signal + noise, params)
    return {"snr_db": snr, "signal_rms": rms, "noise_std": std, "clipped_samples": clipped}


@method("audio.gain", "file", parameters=("db",), required=("db",), suffixes=_WAV)
def gain(src, dst, rng, db):
    value = draw(rng, db, "db")
    signal, params = _read_wav(src)
    scaled = signal * (10.0 ** (value / 20.0))
    if np.max(np.abs(scaled), initial=0.0) >= 1.0:
        raise ValueError(f"Gain {value:.2f} dB would clip {src.name}; lower the gain.")
    _write_wav(dst, scaled, params)
    return {"db": value}


@method(
    "audio.time_shift", "file", parameters=("max_fraction",), required=("max_fraction",),
    suffixes=_WAV, geometric=True,
)
def time_shift(src, dst, rng, max_fraction):
    """Shift with silence padding at fixed length; never wraps around."""
    fraction = float(max_fraction)
    if not 0 < fraction < 1:
        raise ValueError("max_fraction must be in (0, 1).")
    signal, params = _read_wav(src)
    limit = int(fraction * len(signal))
    shift = int(rng.integers(-limit, limit + 1)) if limit else 0
    out = np.zeros_like(signal)
    if shift > 0:
        out[shift:] = signal[:-shift]
    elif shift < 0:
        out[:shift] = signal[-shift:]
    else:
        out[:] = signal
    _write_wav(dst, out, params)
    return {"shift_samples": shift}


def _mask(src, dst, rng, max_width, axis, kind):
    matrix = np.load(src, allow_pickle=False)
    if matrix.ndim != 2:
        raise ValueError(f"{src.name}: expected a 2-D spectrogram, got {matrix.ndim}-D.")
    size = matrix.shape[axis]
    width = int(max_width)
    if not 1 <= width < size:
        raise ValueError(f"max_width must be in [1, {size - 1}] for {src.name}.")
    actual = int(rng.integers(1, width + 1))
    start = int(rng.integers(0, size - actual + 1))
    fill = float(matrix.mean())
    out = matrix.copy()
    index = [slice(None), slice(None)]
    index[axis] = slice(start, start + actual)
    out[tuple(index)] = fill
    with open(dst, "wb") as stream:
        np.save(stream, out, allow_pickle=False)
    return {f"{kind}_start": start, f"{kind}_width": actual, "fill": fill, "axis": axis}


@method("audio.time_mask", "file", parameters=("max_width", "time_axis"), required=("max_width",), suffixes=_NPY)
def time_mask(src, dst, rng, max_width, time_axis=1):
    return _mask(src, dst, rng, max_width, int(time_axis), "time")


@method(
    "audio.frequency_mask", "file", parameters=("max_width", "frequency_axis"),
    required=("max_width",), suffixes=_NPY,
)
def frequency_mask(src, dst, rng, max_width, frequency_axis=0):
    return _mask(src, dst, rng, max_width, int(frequency_axis), "frequency")
