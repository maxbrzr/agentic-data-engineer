---
name: audio
description: Audio datasets where waveform files or existing Mel/log-Mel matrices are the model inputs (classification, anomaly detection, recognition, captioning, event localization, diarization). Covers waveform vs. Mel export modes, speaker/recording splits and the audio validator.
---

# Audio skill

Use this skill when audio recordings or existing numeric Mel/log-Mel
spectrograms are the model inputs.

## Outputs

`processor.py`, the train and test manifests, `report.md` and the selected model-input
files and required annotation assets under `train/` and `test/`.

## File references

Use exactly one model-input column, `audio_file_name`: a scalar path for one file or an
ordered list of paths for several associated files of one observation. Do not mix
audio and feature paths or create extra rows for supporting assets.

## Inspect, associate and clean

- Use format-appropriate readers and incremental integrity checks; do not load
  entire collections or archives just for inspection.
- An observation may be one audio file, an existing Mel matrix or several
  associated files; keep repeated annotations in that row.
- Never invent targets, transcripts, speakers or time boundaries, including by
  listening.
- Name physical quantities precisely and include documented units in column names
  where applicable; never infer an undocumented unit. Expand abbreviations only
  when documented; otherwise keep the source term.
- Do not rewrite transcripts, clamp times or reject outliers merely because they
  are unusual. Resolve duplicate records only when they describe the same
  observation; never merge distinct samples or conflicting targets.
- Do not calculate extra measurements merely for completeness. Treat related
  versions of a recording as related, not independent.
- Do not implement extra prediction tasks merely because metadata could be used as
  a label.

## Model-input representation

Choose and justify one representation for every row in both splits:

| Mode | Model-input files |
| --- | --- |
| Waveform | Original audio (and enabled training derivatives) under `<split>/audio/` |
| Mel/log-Mel | Existing numeric `.npy` matrices copied unchanged to `<split>/features/` (plus enabled training derivatives under `train/features/`) |

- Supported audio formats: `.aac`, `.aif`, `.aiff`, `.flac`, `.m4a`, `.mp3`,
  `.ogg`, `.opus`, `.wav`, `.webm`. Fail clearly for required unsupported formats.
  Copy byte-for-byte with source suffixes; metadata cleaning never authorizes
  audio repair.
- Use Mel/log-Mel only when it already exists in the source. Never create Mel
  representations from waveforms or reconstruct audio from matrices. Load arrays
  safely without pickle.
- The chosen mode also applies to all enabled augmentation derivatives; only
  enabled training augmentation may produce changed files.

## Split specifics

- Keep duplicates and related recordings, sessions or variants in one split.
- Keep speakers disjoint for speaker-independent tasks; for closed-set speaker
  identification speakers may occur in both splits, but recordings/sessions stay
  disjoint.
- Preserve documented open-set, diarization and anomaly exceptions, including
  normal-only training.

## Export

Use stable source-based filenames, portable paths and collision checks. Keep the
original source file names, even when they contain target tokens such as
`normal`/`anomaly`. Replace only owned outputs, remove stale owned
model assets and replace the manifests atomically where practical. Use the complete ordered
path collection as the observation key when unique. Never embed audio bytes or
feature arrays in the manifests and do not add generated audit columns. Use hashes
internally for checks.

## Task schemas

Defaults; if the documented task differs slightly, keep the documented task.

| Task | Target/annotation representation |
| --- | --- |
| Single-label classification | Human-readable `label` |
| Regression | Finite numeric values under the selected target name |
| Multi-label classification | Sorted unique label list with consistent source scalar types |
| Whole-recording recognition, translation or synthesis | Authoritative `text`; translation uses target-language text |
| Segmented recognition/translation | Aligned `start_time`, `end_time`, `text` lists |
| Captioning | `text`, or `captions` lists when multiple captions exist |
| Event localization | Aligned `start_time`, `end_time`, `label` lists |
| Diarization | Aligned `start_time`, `end_time`, `speaker` lists |
| Anomaly/novelty detection | Labels and conditioning required by the source protocol |

## Data augmentation

Follow the system prompt's `Data augmentation` section. Only when it says
augmentation is enabled, load the `audio-augmentation` skill after the original
split is frozen and follow it completely. Otherwise export originals only and do
not load that skill.

## Validation

For scalar `audio_file_name` values in waveform mode, call the MCP tool
`validate_audio` (Pi: `mcp__ade_tools__validate_audio`; OpenCode: `ade-tools_validate_audio`) with
`run_dir=output_dir` and `file_column="audio_file_name"`. Fix reported problems
until `ok` is true. If the tool is unavailable, report validation as blocked,
not passed. Pass `target_col=split_target_col` for
classification or scalar anomaly labels, with `multi_label` set appropriately.
For regression, structured targets and documented empty-label cases, pass
`target_col=None` and implement task-specific checks. Pass every list-valued
column to `list_columns`. Cross-split content checks are always enabled by this tool.

The waveform validator checks non-empty manifests and audio directories, matching
schemas, unique complete references, path safety, exact directory coverage,
supported extensions, file signatures, readable WAV headers/frames and byte
duplicates within and across splits.

For Mel mode, run equivalent checks yourself (the audio validator cannot read
`.npy` manifests): non-empty splits, identical schemas, unique keys, safe paths
inside the matching split's `features/` directory and exact directory coverage. Load with `allow_pickle=False`, check
finite non-empty numeric arrays and consistency with documented shapes, axes and
feature settings. Do not invent missing extraction settings. Verify copies
against source files.

For list-valued `audio_file_name` values, build an in-memory file-level validation view
of every referenced path and apply the component checks to it, while validating
targets, keys, ordering, annotations and groups on the observation table. Never
write the flattened view.

For both modes verify targets and annotation semantics, source-copy hashes,
original/derived counts, group boundaries and exact byte/decoded-content
duplication within and across splits. Do not remove distinct valid observations to
conceal duplicate or grouping conflicts.

Report the chosen representation and its settings in addition to the skeleton's
report items.
