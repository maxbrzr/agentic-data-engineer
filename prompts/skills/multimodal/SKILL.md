---
name: multimodal
description: Datasets where one observation combines model inputs from two or more modalities, e.g. an image plus tabular attributes or measurements, an image plus sensor time series, or audio plus tabular measurements. Covers modality coverage analysis, the decision whether a sparsely available modality is worth including or whether to fall back to one modality, the joint one-row-per-observation schema, per-modality export and validation.
---

# Multimodal skill

Use this skill when the documented task needs model inputs from two or more
modalities for the same observation, for example a product image together with
tabular measurements, or a camera image together with the force/torque series of
the same attempt. Descriptive metadata that is not a model input (IDs, file
properties, acquisition notes) does not make a dataset multimodal; use the
single-modality skill then.

This skill governs how modalities are combined. For the rules of each included
modality (formats, inspection, cleaning, task schemas, export layout,
validators), also load the skill of that modality (`tabular`, `image`, `audio`,
`document`) as described in the system prompt. Where this skill and a component
skill disagree, this skill takes precedence for the combination; the component
skill applies to everything that concerns its own modality only.

## Outputs

`processor.py`, the train and test manifests, `report.md` and the selected model-input
files and required annotation assets of every included modality under `train/`
and `test/`.

## Modality inventory and coverage

Before designing the schema, inventory every modality with bounded inspection
and measure how they relate:

- The observation grain shared by the modalities: what one observation is in
  the documented task (an attempt, a product, a recording, a patient visit) and
  which keys identify it in every modality.
- How each modality links to that observation: explicit IDs, documented file
  stems, relative paths, capture keys or timestamps. Never link by directory
  order, sorted lists or row position. Validate the cardinality of each link
  (one image per observation, several views, one series file, many rows).
- Coverage per modality: the number and share of observations that have a usable
  instance of the modality, overall and per target class, per relevant group
  (subject, machine, slot, session, site) and per official partition.
- Whether availability depends on the target or on a group: for example images
  that exist mostly for failures, or sensors that were only installed on some
  machines. Such dependence biases a complete-case population and can let the
  mere presence of a modality reveal the target.
- Alignment of modalities in time where relevant: clocks, sampling rates and the
  documented relationship between, for example, a frame and a sensor window.

## Decide which modalities to include

Compare at least these designs with concrete numbers:

1. **All relevant modalities, complete cases:** only observations that have
   every included modality.
2. **Each single modality alone, on its own full population**, in particular the
   modality with the highest coverage.
3. **Intermediate combinations** when more than two modalities exist.

For each design report the observation count and the loss against the largest
population, the classes or target range that remain, the groups that remain, the
resulting test size and coverage, and the expected information the extra modality
adds for the documented task.

Include a sparsely available modality only when the documented task needs it or
its expected information gain outweighs the loss. Prefer the larger population
without it when the loss is large, when classes, target ranges or protected groups
disappear or become too small for a leakage-safe split with required coverage, or
when availability depends on the target. Never decide by convenience, speed or
which design makes validation easiest. Record the comparison table and the
decision in `report.md` (section `Modality selection`) and repeat it in the
completion response. If the decision is a single modality, follow that modality's
skill alone for the remaining run and state this in `Modality and skill`.

Observations lacking an included modality are ineligible under the skeleton's
*Missing values* rules; never fill a missing modality with placeholder files,
blank images, zero series or copies from other observations.

## Observation grain and alignment

- One row per observation; all its modalities stay in that row. The
  observation is the unit the documented task labels and predicts (an attempt,
  a product, a visit), which is also the unit the split keeps together.
- Several files of one modality for one observation (views, frames) stay
  together in that modality's reference column as an ordered list with a
  documented order.
- **Sensor and other time-series data of an observation** go into one series
  file per observation, referenced by `series_file_name`; the manifest keeps one
  row per observation, never one row per time point. Inside the series file
  follow the `tabular` skill's time-series rules: one row per aligned time point,
  one column per sensor channel, a timestamp or integer time-index column, raw
  measured values, exact joins first and bounded nearest-time joins otherwise,
  no interpolation, no averaging and no window statistics.
  - Join the streams of one observation into one series file when they align
    exactly (same timestamps, or the same row count without timestamps).
    Streams that cannot be aligned without interpolation (different rates or
    clocks) get one series file each; `series_file_name` then holds an ordered
    list with a documented order.
  - Leave columns that leak the target out of the series file, exactly as you
    would leave them out of a manifest. In experiments where the target is a
    controlled factor (e.g. an insertion position error that was commanded),
    the reference/commanded streams and the measured streams that track them
    (poses following a reference pose) record that factor and are leakage;
    keep only genuine response measurements (e.g. force/torque, images).
    Run the leakage probe of the system prompt (*Validate*) on every stream
    and report which streams were excluded and why.
  - `parse()` returns the observation table with the series loaded (for example
    as one DataFrame per observation) or as references to its source files;
    `process()` writes each series file in the manifest's format
    (`<split>/series/<observation_id>.<fmt>`) with a fixed column order, row
    order and float formatting, so a rerun reproduces it byte for byte.
  - Observation-level labels and attributes (target, slot, case) belong in the
    manifest only, not repeated in every series row.
- One row per time point in the manifest is right only when the documented task
  labels or predicts individual time points (per-frame labels, forecasting the
  next value). Then each file that belongs to a whole recording is referenced in
  every row of that recording, and a file tied to one time point (a video frame
  with a capture time) is attached only to the time point it matches under the
  bounded nearest-time rules. State in `report.md` why this grain was needed.
- Report alignment boundaries, tolerances and time offsets.
- Tabular model-input columns follow the `tabular` skill's fixed preprocessing in
  `parse()`.

## File references

- Every file-based modality gets exactly one reference column named
  `<modality>_file_name`: `image_file_name`, `audio_file_name`,
  `document_file_name` or `series_file_name`, each holding a scalar path or an
  ordered list.
- Tabular model inputs of the observation itself (one value per observation)
  are ordinary manifest columns.
- Do not add further path, basename, stem or provenance columns; document the
  mapping of every reference column in `report.md`.

## Export layout

Copy every referenced file byte-for-byte with its source suffix into the
directory of its modality inside its observation's split:

| Modality | Directory |
| --- | --- |
| Images | `<split>/images/` |
| Audio or existing Mel matrices | `<split>/audio/` or `<split>/features/` |
| Documents | `<split>/documents/` |
| Time series (one file per observation, written by `process()`) | `<split>/series/` |
| Masks and other annotations | `<split>/masks/`, `<split>/annotations/` |

Copy a file referenced by several rows once. Never place files of different
modalities in the same directory. Do not resize, re-encode, resample or convert
any model-input file. Series files are the one exception to byte-for-byte
copies: `process()` writes them from the parsed source values, unchanged except
for the documented join and the fixed type encoding. The host re-runs
`process()` after your run and requires every file below `train/` and `test/`,
series files included, to be byte-identical.

## Split specifics

- Split by the entity that links the modalities (subject, machine, session, slot,
  recording, product). All modalities of one observation and all observations
  that share a source recording, a near-identical frame sequence or a group stay
  in the same split. With a per-time-point manifest, all time points of a
  recording and every row that references the same file stay in the same split.
- Check leakage across modalities: identifiers, paths, file names, timestamps or
  tabular fields that encode the target, and recording or batch effects shared by
  train and test.
- The split is computed on the population of the chosen design; a design change
  requires recomputing the split.

## Data augmentation

There is no multimodal augmentation skill yet. Export originals only, even if the
system prompt enables augmentation. Never create `augmentation.csv`, an
augmentation preview or derived files to satisfy an augmentation requirement. State
in `report.md` and the completion response that augmentation is unavailable for
multimodal observations.

## Validation

- For scalar image references, call the MCP tool `validate_image` with
  `run_dir=output_dir` and `file_column="image_file_name"`. Pass
  `allow_repeated_files=True` only for a per-time-point manifest, where a
  recording-level image repeats across the rows of its recording; all other
  image checks stay active.
- For every other `<modality>_file_name` column, run that modality's validator
  with the matching `file_column` where one exists (e.g. `validate_audio`
  with `run_dir=output_dir` and `file_column="audio_file_name"`); otherwise build an in-memory file-level
  view with each referenced path once and run the equivalent checks yourself:
  non-empty splits, safe POSIX paths inside the matching split directory, exact
  directory coverage, readable files with the expected format, source hashes,
  and duplicates within and across splits. Never write the flattened view.
- Call the MCP tool `validate_tabular` on the exported manifests as described in
  the `tabular` skill; pass the `<modality>_file_name` reference columns in
  `exclude_from_numeric`, the observation ID as a key column and, when several
  observations share a recording or group, that group as a group column.
- For `series_file_name`, call the MCP tool `validate_series` (Pi:
  `mcp__ade_tools__validate_series`; OpenCode: `ade-tools_validate_series`) with
  `run_dir=output_dir` and `time_col` set to the series files' time column;
  pass non-channel columns of the series files in `exclude_from_numeric`. It
  checks paths below `<split>/series/`, one file per observation, exact
  directory coverage, identical columns per stream, a strictly increasing time
  column, numeric finite channels, no empty cells and no byte-identical files
  within or across splits, and returns the file counts, the columns and the
  minimum, median and maximum series length; put these in `report.md`. It does
  not compare values with the sources: verify in memory that each series file
  holds exactly the source values of its observation.
- Verify that every observation has every included modality, that all
  modalities of an observation sit in the same split, and that the links between
  modalities match the source keys.

In `report.md` additionally cover the modality coverage, the design comparison,
the reference columns and their directories, the series file schema (columns,
time column, length range) and the alignment of the modalities.
