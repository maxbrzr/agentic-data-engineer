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
    """Read a PCM WAV file as float samples in [-1, 1) with shape (frames, channels)."""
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
    """Scale the amplitude by ``db``; raises instead of clipping."""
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
    """Fill a random band of a 2-D spectrogram along ``axis`` with its mean."""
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
    """SpecAugment time masking: replace up to ``max_width`` consecutive frames."""
    return _mask(src, dst, rng, max_width, int(time_axis), "time")


@method(
    "audio.frequency_mask", "file", parameters=("max_width", "frequency_axis"),
    required=("max_width",), suffixes=_NPY,
)
def frequency_mask(src, dst, rng, max_width, frequency_axis=0):
    """SpecAugment frequency masking: replace up to ``max_width`` consecutive bands."""
    return _mask(src, dst, rng, max_width, int(frequency_axis), "frequency")


# -- spectral processing, implemented here so it ships with the dataset ---------------
# librosa / ffmpeg are deliberately not used: their output changes between
# versions, while this code is vendored into every augmented package.

_N_FFT = 2048
_HOP = 512


def _window(n: int) -> np.ndarray:
    """Periodic Hann window of length ``n``."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)  # periodic Hann


def _stft(x: np.ndarray, n_fft: int = _N_FFT, hop: int = _HOP) -> np.ndarray:
    """Short-time Fourier transform with centered (reflect-padded) frames."""
    pad = n_fft // 2
    padded = np.pad(x, (pad, pad), mode="reflect" if len(x) > pad else "constant")
    count = 1 + max(0, (len(padded) - n_fft) // hop)
    frames = np.stack([padded[i * hop: i * hop + n_fft] for i in range(count)])
    return np.fft.rfft(frames * _window(n_fft), axis=1)


def _istft(spec: np.ndarray, length: int, n_fft: int = _N_FFT, hop: int = _HOP) -> np.ndarray:
    """Inverse STFT by overlap-add, trimmed or padded to ``length`` samples."""
    window = _window(n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * window
    total = n_fft + hop * (len(frames) - 1)
    out = np.zeros(total)
    norm = np.zeros(total)
    for i, frame in enumerate(frames):
        out[i * hop: i * hop + n_fft] += frame
        norm[i * hop: i * hop + n_fft] += window ** 2
    out = np.divide(out, norm, out=np.zeros_like(out), where=norm > 1e-10)
    pad = n_fft // 2
    out = out[pad: pad + length]
    return np.pad(out, (0, max(0, length - len(out))))


def _phase_vocoder(spec: np.ndarray, rate: float, hop: int = _HOP, n_fft: int = _N_FFT) -> np.ndarray:
    """Time-scale an STFT by ``rate`` while keeping phase continuity."""
    steps = np.arange(0, spec.shape[0], rate)
    advance = 2.0 * np.pi * hop * np.arange(spec.shape[1]) / n_fft
    padded = np.concatenate([spec, np.zeros((2, spec.shape[1]), dtype=spec.dtype)])
    phase = np.angle(spec[0])
    out = np.zeros((len(steps), spec.shape[1]), dtype=complex)
    for t, step in enumerate(steps):
        base = int(step)
        left, right = padded[base], padded[base + 1]
        alpha = step - base
        magnitude = (1.0 - alpha) * np.abs(left) + alpha * np.abs(right)
        out[t] = magnitude * np.exp(1j * phase)
        delta = np.angle(right) - np.angle(left) - advance
        delta -= 2.0 * np.pi * np.round(delta / (2.0 * np.pi))
        phase = phase + advance + delta
    return out


def _stretch(x: np.ndarray, rate: float) -> np.ndarray:
    """Pitch-preserving time stretch of one channel; rate > 1 is faster/shorter."""
    length = int(round(len(x) / rate))
    return _istft(_phase_vocoder(_stft(x), rate), length)


def _resample(x: np.ndarray, length: int) -> np.ndarray:
    """Band-limited (FFT) resampling of one channel to ``length`` samples."""
    if length == len(x):
        return x.copy()
    spectrum = np.fft.rfft(x)
    target = np.zeros(length // 2 + 1, dtype=complex)
    keep = min(len(spectrum), len(target))
    target[:keep] = spectrum[:keep]
    return np.fft.irfft(target, n=length) * (length / len(x))


def _per_channel(signal: np.ndarray, function) -> np.ndarray:
    """Apply a one-channel function to every channel of a signal."""
    return np.stack([function(signal[:, c]) for c in range(signal.shape[1])], axis=1)


@method(
    "audio.time_stretch", "file", parameters=("rate",), required=("rate",),
    suffixes=_WAV, geometric=True,
)
def time_stretch(src, dst, rng, rate):
    """Change speed, keep pitch (phase vocoder). Duration changes; nothing is cropped."""
    value = draw(rng, rate, "rate")
    if not 0.5 <= value <= 2.0:
        raise ValueError("rate must be in [0.5, 2].")
    signal, params = _read_wav(src)
    out = _per_channel(signal, lambda x: _stretch(x, value))
    clipped = _write_wav(dst, out, params)
    return {"rate": value, "frames": int(out.shape[0]), "clipped_samples": clipped,
            "n_fft": _N_FFT, "hop": _HOP}


@method("audio.pitch_shift", "file", parameters=("semitones",), required=("semitones",), suffixes=_WAV)
def pitch_shift(src, dst, rng, semitones):
    """Shift pitch, keep duration: stretch by 2^(-s/12), then resample back to the original length."""
    steps = draw(rng, semitones, "semitones")
    if not -12.0 <= steps <= 12.0:
        raise ValueError("semitones must be in [-12, 12].")
    signal, params = _read_wav(src)
    rate = 2.0 ** (-steps / 12.0)
    length = signal.shape[0]
    out = _per_channel(signal, lambda x: _resample(_stretch(x, rate), length))
    clipped = _write_wav(dst, out, params)
    return {"semitones": steps, "clipped_samples": clipped, "n_fft": _N_FFT, "hop": _HOP}


@method(
    "audio.reverb", "file", parameters=("rt60", "wet"), required=("rt60", "wet"), suffixes=_WAV,
)
def reverb(src, dst, rng, rt60, wet):
    """Convolve with a seeded synthetic room impulse response (exponentially decaying noise).

    Output keeps the input length (the reverb tail is cut) and its peak level.
    """
    decay = draw(rng, rt60, "rt60")
    mix = draw(rng, wet, "wet")
    if not 0.05 <= decay <= 3.0 or not 0.0 < mix <= 1.0:
        raise ValueError("rt60 must be in [0.05, 3] s and wet in (0, 1].")
    signal, params = _read_wav(src)
    taps = max(2, int(decay * params.framerate))
    t = np.arange(taps) / params.framerate
    rir = np.round(rng.normal(0.0, 1.0, taps), 9) * np.exp(-6.907755278982137 * t / decay)
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2))
    size = signal.shape[0] + taps - 1
    n = 1 << (size - 1).bit_length()
    kernel = np.fft.rfft(rir, n)
    wet_signal = _per_channel(signal, lambda x: np.fft.irfft(np.fft.rfft(x, n) * kernel, n)[: len(x)])
    out = (1.0 - mix) * signal + mix * wet_signal
    peak_in = float(np.max(np.abs(signal), initial=0.0))
    peak_out = float(np.max(np.abs(out), initial=0.0))
    if peak_out > 0 and peak_in > 0:
        out = out * (peak_in / peak_out)
    clipped = _write_wav(dst, out, params)
    return {"rt60": decay, "wet": mix, "rir": "synthetic exponential noise", "rir_taps": taps,
            "tail": "cut to input length", "normalization": "input peak", "clipped_samples": clipped}


@method(
    "audio.time_warp", "file", parameters=("max_shift", "time_axis"), required=("max_shift",),
    suffixes=_NPY, geometric=True,
)
def time_warp(src, dst, rng, max_shift, time_axis=1):
    """SpecAugment time warping: move one frame by up to max_shift, piecewise-linear."""
    matrix = np.load(src, allow_pickle=False)
    if matrix.ndim != 2:
        raise ValueError(f"{src.name}: expected a 2-D spectrogram, got {matrix.ndim}-D.")
    axis = int(time_axis)
    work = np.moveaxis(matrix, axis, 1).astype(float)
    frames = work.shape[1]
    shift_limit = int(max_shift)
    if not 1 <= shift_limit < frames // 2:
        raise ValueError(f"max_shift must be in [1, {frames // 2 - 1}] for {src.name}.")
    center = int(rng.integers(shift_limit, frames - shift_limit))
    shift = int(rng.integers(-shift_limit, shift_limit + 1))
    source_points = np.array([0, center, frames - 1], dtype=float)
    target_points = np.array([0, center + shift, frames - 1], dtype=float)
    positions = np.interp(np.arange(frames), target_points, source_points)
    warped = np.stack([np.interp(positions, np.arange(frames), band) for band in work])
    out = np.moveaxis(warped, 1, axis).astype(matrix.dtype)
    with open(dst, "wb") as stream:
        np.save(stream, out, allow_pickle=False)
    return {"center": center, "shift": shift, "axis": axis}


# -- Mixup (same-class; both partners are original training rows) -----------------------


def _mixup(ctx, sources, weight, per_source, class_column, suffix, read, write, combine):
    """Shared same-class Mixup: pick a partner per source row and mix with weight λ."""
    column = class_column or ctx.table.target
    if column is None:
        raise ValueError("Mixup needs class_column= or an Augmenter target=.")
    copies = int(per_source)
    if not 1 <= copies <= 10:
        raise ValueError("per_source must be in [1, 10].")
    by_class: dict[str, list[int]] = {}
    for i in sources:
        by_class.setdefault(str(ctx.table.rows[i][column]), []).append(i)
    out = []
    for a in sources:
        partners = [b for b in by_class[str(ctx.table.rows[a][column])] if b != a]
        if not partners:
            continue
        path_a = ctx.asset(a)
        if path_a.suffix.lower() != suffix:
            raise ValueError(f"Mixup expects {suffix} files, got {path_a.name}.")
        for v in range(copies):
            seed = ctx.seed_for(a, v)
            rng = np.random.default_rng(seed)
            b = partners[int(rng.integers(len(partners)))]
            lam = draw(rng, weight, "weight")
            if not 0.0 < lam < 1.0:
                raise ValueError("weight must lie strictly between 0 and 1.")
            name, target = ctx.new_asset(a, v)
            info = write(target, *combine(read(path_a), read(ctx.asset(b)), lam))
            row = dict(ctx.table.rows[a])
            row[ctx.file_column] = name
            out.append((row, [a, b], seed, {"weight_first": lam, "weight_second": 1.0 - lam, **info}))
    if not out:
        raise ValueError("No class has two selected rows to mix.")
    return out


@method(
    "audio.waveform_mixup", "set", parameters=("weight", "per_source", "class_column"),
    required=("weight",), files=True,
)
def waveform_mixup(ctx, sources, weight, per_source=1, class_column=None):
    """lam * a + (1 - lam) * b for same-class WAV pairs; b is zero-padded or cut to a's length."""
    def combine(first, second, lam):
        """Mix two waveforms; the partner is zero-padded or cut to the first one's length."""
        (x, params_a), (y, params_b) = first, second
        if (params_a.framerate, params_a.nchannels) != (params_b.framerate, params_b.nchannels):
            raise ValueError("Mixup partners differ in sample rate or channels.")
        aligned = np.zeros_like(x)
        n = min(len(x), len(y))
        aligned[:n] = y[:n]
        return lam * x + (1.0 - lam) * aligned, params_a, {"alignment": "start; partner padded/cut"}

    def write(target, mixed, params, info):
        """Write the mixed waveform and record clipped samples."""
        return {**info, "clipped_samples": _write_wav(target, mixed, params)}

    return _mixup(ctx, sources, weight, per_source, class_column, ".wav", _read_wav, write, combine)


@method(
    "audio.spectrogram_mixup", "set", parameters=("weight", "per_source", "class_column"),
    required=("weight",), files=True,
)
def spectrogram_mixup(ctx, sources, weight, per_source=1, class_column=None):
    """lam * A + (1 - lam) * B for same-class .npy matrices of identical shape."""
    def read(path):
        """Load a spectrogram matrix."""
        return np.load(path, allow_pickle=False)

    def combine(a, b, lam):
        """Mix two spectrograms of identical shape."""
        if a.shape != b.shape:
            raise ValueError(f"Spectrogram Mixup needs identical shapes, got {a.shape} and {b.shape}.")
        return (lam * a + (1.0 - lam) * b).astype(a.dtype), {"alignment": "identical shapes"}

    def write(target, mixed, info):
        """Save the mixed spectrogram."""
        with open(target, "wb") as stream:
            np.save(stream, mixed, allow_pickle=False)
        return info

    return _mixup(ctx, sources, weight, per_source, class_column, ".npy", read, write, combine)
