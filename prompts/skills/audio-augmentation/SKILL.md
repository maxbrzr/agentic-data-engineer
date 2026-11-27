---
name: audio-augmentation
description: Training-data augmentation for audio datasets (waveform noise, shift, pitch, speed, gain, reverb, Mixup; Mel masking, time warping, Mixup) written as augment.py with the ade_augment library. Use ONLY when the system prompt's Data augmentation section says augmentation is enabled and the audio skill was selected.
---

# Audio augmentation skill

Load this skill only when the system prompt's `Data augmentation` section states
that augmentation is enabled, and only after the `audio` skill has been loaded and
the original train/test split is frozen. In this skill, "main prompt" means the
system prompt together with the `audio` skill.

General augmentation rules: augment training data only; never augment test data
and never modify raw source files or the canonical split. Every derivative is
generated from one or more original training observations and keeps their
targets. Reproducibility, seeding and lineage are handled by the `ade_augment`
library; your job is to choose justified methods, parameters and counts.

## Scope

Loading this skill requires actual additional training observations in
the train manifest. Keep original train/test membership fixed and retain all originals.
Use waveform methods on audio or feature methods on existing Mel/log-Mel matrices;
never compute new spectrograms from audio. No model training is required.

Support recording-level classification and whole-recording transcripts when the
chosen method preserves their meaning. Preserve every known target and annotation;
reject methods that would change timed annotations, speaker identity or other
retained targets. Missing annotations are not evidence that a method is safe.
If no method is justified, stop with a clear explanation rather than inventing
variants, switching tasks or claiming augmentation succeeded.

## How augmentation works here

Augmentation is code, not a tool call (`<fmt>` below is the manifest format
from the system prompt, `csv` or `parquet`): you write `output_dir/augment.py`,
which the published dataset ships next to `processor.py`. After `process()`
has written the canonical split, `augment(split_dir)` adds
`train_augmented.<fmt>`, `augmentation.csv` and
`train/augmented/`. It never changes `train.<fmt>`,
`test.<fmt>` or existing assets. The host re-runs `process()` and
`augment()` in an isolated container and rejects the run unless all four
manifests/audit files are byte-identical.

`augment.py` may only use the installed `ade_augment` library. The host parses
it and rejects anything else (other imports, loops, file access, numpy,
computed arguments). The allowed shape is:

```python
"""<one line: what is augmented and why>"""
from pathlib import Path

from ade_augment import Augmenter, audio

SEED = 42


def augment(split_dir: Path) -> None:
    aug = Augmenter(split_dir, seed=SEED, target="<split-driving target>")
    aug.apply(audio.noise, snr_db=[15, 30])
    aug.apply(audio.gain, db=[-6, -1])
    aug.write()
```

- `Augmenter(split_dir, seed=..., target=..., file_column=...)`: `target`
  names the split-driving target (needed for class balancing);
  `file_column` is only needed when the manifest has several
  `*_file_name` columns.
- `aug.apply(<method>, copies=1, where={"column": value or [values]}, **params)`:
  one call per method. `copies` variants per selected original training row
  (per-row methods); `where` restricts the source rows, e.g. to one class.
  Parameters given as `[low, high]` are sampled per variant; a scalar is fixed.
  Methods are applied to originals only, never chained on derivatives.
- Arguments must be literals or UPPER_CASE module constants.
- The library derives every variant's seed from `SEED`, names files
  collision-free, keeps targets and all non-transformed columns, records the
  realized parameters and writes the lineage audit. Do not write
  `augmentation.csv` yourself.
- Unknown parameters, missing required ones, a `where` that selects nothing
  and geometric methods on data with annotation columns (masks, boxes,
  segments) raise errors; fix the call instead of working around it.

Workflow:

1. Freeze the canonical split first: `process(dataset_dir, output_dir)` has
   written `train.<fmt>`/`test.<fmt>` and their assets.
2. Choose methods and counts (next section) and write `output_dir/augment.py`.
3. Run it from a scratch script in `/tmp`: load `output_dir/augment.py` and
   call `augment(output_dir)`. Run it twice and confirm that
   `train_augmented.<fmt>` and `augmentation.csv` are unchanged.
4. Listen-free sanity check: compare durations, sample rates and RMS of a few
   variants with their parents (from `augmentation.csv`).
5. Validate (see below), adjust methods or counts in `augment.py` and rerun
   until validation passes.

## Choose methods

Select methods, strengths and variant counts from task evidence and original
training data, without universal numeric defaults or test-data tuning. Explain
label preservation, parameter ranges and sampling rules. Apply only justified
methods. Use a selected method per derivative; SpecAugment is a named composite.

**Time domain: waveform samples**

| Method | Operation and requirements |
| --- | --- |
| Noise injection | Add zero-mean Gaussian noise scaled to a chosen SNR from signal/noise RMS; record the RMS convention and achieved SNR. Avoid tasks defined by noise or weak events; skip silent inputs. |
| Time shifting | Shift with silence padding, never wrap. Specify fixed or extended duration; a fixed-length shift may discard only verified irrelevant silence. Reject when timing annotations would become invalid. |
| Pitch shifting | Change pitch while preserving duration; only when pitch does not define any target. |
| Changing speed | Pitch-preserving time stretching; only when tempo/duration are not target-defining and retained annotations remain valid. Do not crop to force the original length. |
| Amplitude scaling | Multiply by a gain factor without clipping; only when absolute level is irrelevant. |
| Reverberation | Convolve with a local or reproducibly simulated RIR. Justify room conditions and record RIR provenance, normalization, wet/dry balance and tail handling. |
| Waveform Mixup | Weighted sum of compatible, aligned waveforms; follow the shared Mixup rules below. |

**Time-frequency domain: Mel/log-Mel matrices**

| Method | Operation and requirements |
| --- | --- |
| Time masking | Replace consecutive frames across all bands; retain enough task evidence. |
| Frequency masking | Replace consecutive bands across all frames; preserve decisive frequency evidence. |
| Spectrogram Mixup | Weighted sum of matrices with matching feature definitions and documented time alignment. |
| SpecAugment | Combine time/frequency masking and optionally time warping. State the components; the original method includes warping. |

Apply waveform methods only to audio inputs and time-frequency methods only to existing
Mel/log-Mel matrices. Do not extract new spectrograms from audio. Keep channel
operations synchronized. Record mask positions/fill values and warp mappings;
zero in a log-spectrogram need not mean silence. Never reconstruct augmented Mel
matrices into audio. For Mel methods, establish frequency/time/channel axes and
value scaling from source evidence first. Skip methods needing unknown settings;
do not guess axes or treat padding as signal. Bound masks by valid frames/bands
and retain enough evidence for the task. State whether SpecAugment includes warping.

For either Mixup, restrict use to single-label classification with distinct original
training partners sharing that label and compatible known annotations. This is a
same-class mixing variant; ordinary Mixup also interpolates labels. Whole-recording
transcripts cannot be preserved merely by mixing their recordings. Equal labels
alone do not prove that a mixture preserves the task. Missing targets are not evidence of compatibility. Record
non-negative weights summing to one, with both partners contributing, and any
alignment/padding. Require matching sample rates/channel meanings for waveform
mixing and matching feature definitions for Mel mixing; never mix splits.
Different-class weighted labels require a different target schema and are excluded. Mixing log-Mel matrices is not
equivalent to waveform mixing.

## Library methods

| Skill method | Library call | Parameters |
| --- | --- | --- |
| Noise injection | `audio.noise` | `snr_db` (SNR relative to the signal RMS) |
| Time shifting | `audio.time_shift` | `max_fraction` of the length; silence padding, fixed length |
| Pitch shifting | `audio.pitch_shift` | `semitones` (±12); duration kept |
| Changing speed | `audio.time_stretch` | `rate` (0.5-2, > 1 = faster); pitch kept, duration changes, nothing cropped |
| Amplitude scaling | `audio.gain` | `db`; a gain that would clip raises an error |
| Reverberation | `audio.reverb` | `rt60` seconds (0.05-3), `wet` (0-1); seeded synthetic RIR, tail cut, input peak kept |
| Waveform Mixup | `audio.waveform_mixup` | `weight` λ of the first partner (0-1, exclusive), `per_source`, optional `class_column`; same-class partners only |
| Time masking | `audio.time_mask` | `max_width` frames, `time_axis` (default 1); fill = matrix mean |
| Frequency masking | `audio.frequency_mask` | `max_width` bands, `frequency_axis` (default 0) |
| Spectrogram Mixup | `audio.spectrogram_mixup` | as waveform Mixup; identical shapes required |
| SpecAugment | `audio.time_warp` + `audio.time_mask` + `audio.frequency_mask` | `time_warp`: `max_shift` frames, `time_axis` |

Waveform methods take 8/16/32-bit PCM WAV; spectrogram methods take 2-D
`.npy` matrices. Pitch shifting and time stretching use the library's own
phase vocoder (n_fft 2048, hop 512) and FFT resampling, and reverb a synthetic
exponentially decaying noise RIR, so results are reproducible from the shipped
library. Recorded RIR settings, Mixup weights, alignment and clipped-sample
counts appear in `augmentation.csv`. Recorded RIR files from the dataset are
not supported yet.

## Validate and report

Call the MCP tool `validate_augmentation` (Pi: `mcp__ade_tools__validate_augmentation`; OpenCode:
`ade-tools_validate_augmentation`) with `run_dir=output_dir`,
`modality="audio"` and `target_columns` set to every target that must be
preserved (including alternative targets), plus `multi_label_columns` where
applicable. It compares `train.<fmt>` with
`train_augmented.<fmt>` and `augmentation.csv`: originals preserved
byte for byte, audit coverage, lineage hashes, targets preserved. Fix
problems in `augment.py` and repeat until `ok` is true. If the tool is
unavailable, report augmentation validation as blocked, never as passed.

Report in `report.md`: chosen and rejected methods with evidence, parameter
ranges, `copies`/count policy, `SEED`, original and augmented counts per class,
validation results and the paths of `augment.py`, `train_augmented`,
`augmentation.csv`. Claim success only after real variants exist and
validation passes.
