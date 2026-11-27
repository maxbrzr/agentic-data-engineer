---
name: tabular
description: Tabular and time-series data (CSV, TSV, delimited TXT, Excel, Parquet, JSON/JSON-LD) where table columns or sensor measurements are the model inputs. Covers joins, time-series alignment, preprocessing/encoding and the tabular validator.
---

# Tabular skill

Use this skill when the model inputs are table columns or time-indexed
measurements. Sources may contain one or several related, nested or
schema-inconsistent tables in CSV, TSV, delimited TXT, Excel, Parquet, JSON or
JSON-LD, with ordinary or time-indexed rows. Process only tabular features; other
modalities may be inventoried or referenced but never interpreted as inputs.

## Outputs

`processor.py`, the train and test manifests, `report.md`. Raw files are copied only if
rows reference files needed to use the observations (see Export).

## File references

When an observation references files, export that reference once in a column
named after the file's modality (`<modality>_file_name`, e.g. `image_file_name`).
Keep values such as source table names internal when needed for joins, grouping
or validation, and document path mappings in `report.md`. Purely tabular datasets
without per-observation files need no file reference column.

## Large-table inspection

- Before opening a table, inspect sizes with `ls -lh` or `du` and estimate row
  counts with format metadata or `wc -l`.
- Inspect delimited tables with a bounded sample such as `head` and
  `pd.read_csv(..., nrows=100)`; select only relevant columns when possible.
- For Excel, Parquet and JSON, inspect sheet names, Parquet metadata, schemas and
  bounded row samples instead of materializing complete tables.
- Compute whole-table counts, missingness, ranges and frequencies with chunked
  reads (`pd.read_csv(..., chunksize=...)`) or format-native batch scanning.
  Never paste full rows or large table contents into the conversation.
- Load complete tables only in the processor or a deliberate validation step after
  estimating safe memory use.

Additionally determine delimiters, header rows, preambles, the grain and natural
key of every table, foreign keys and join cardinalities, schema differences across
files (renamed, missing, reordered or type-conflicting columns), constant and
free-text columns, units embedded in strings, and outliers that indicate parsing
errors. Check whether documentation defines row order as meaningful (streams,
event sequences, cycles, production order) and whether sequence-like columns
(cumulative usage, cycle or step number, monotonic IDs) provide ordering evidence;
check whether they reset within a source or entity.

## Preserve raw observations

Merge related raw tables at their supported observation grain into one
DataFrame; do not replace raw observations with summaries or engineered aggregate
features. Do not turn time series into window-level means, standard deviations,
extrema, RMS values or other statistics, even to reduce memory or table size. If
the only available observations are already summaries, retain that grain and
document it.

## Time-series data

For time-series data only (whether or not a time index already exists). In a
multimodal run, the `multimodal` skill sets the manifest grain (one row per
observation, with one series file per observation); the rules below then apply
inside each series file.

- Merge related streams from multiple devices and sensors into shared
  observations in `parse()`. One row is one aligned time point within the same
  subject, entity or recording, with separate measurement columns per device and
  sensor, plus a timestamp column. Stacking streams as rows, or merging sensors
  only within each device, is not acceptable when devices were recorded together.
  The final measurement columns must distinguish the selected devices and
  sensors; device identity must not remain the row axis of the joint observation.
- Streams that record a controlled factor of the experiment (commanded,
  reference or setpoint channels, and measurements that only track them) are
  leakage when that factor defines the target; exclude them as described in the
  system prompt (*Explore*, *Validate*), even if they were recorded jointly.
- Select a consistent set of jointly recorded devices/sensors and overlapping
  periods with usable coverage. Missing devices for some subjects or recordings
  justify excluding those subjects, recordings, devices or periods, even if this
  loses otherwise valid data. Compare feasible combinations by temporal coverage
  and task relevance; document the choice and losses. Do not reject cross-device
  alignment merely to retain every subject or device. Use compatible device roles
  across recordings only when the source supports that association.
- Group by shared subject, entity and recording, not by device alone; never merge
  unrelated recordings. Check timestamp units, clock origins, offsets, resets,
  sampling intervals and overlap. Use measurement time rather than arrival or
  reception time whenever available, and normalize measurement clocks only with
  local evidence. If measurement clocks cannot be aligned reliably, report that
  limitation instead of silently substituting arrival time. Use arrival time only
  when measurement timestamps are absent, and document this fallback. Different
  rates or missing exact timestamp matches are reasons to align, not to abandon
  merging.
- Prefer exact timestamp joins where timestamps match, otherwise bounded
  nearest-time matching to a reference stream (directional for forecasting, or
  constrained one-to-one when sample reuse is inappropriate). Avoid binning and
  regular grids; use them only when nearest-time matching is demonstrably not
  feasible, and justify why. Any method must preserve measured values and satisfy
  the constraints below. Check the chosen tolerance on representative recordings
  by time offsets, retained coverage, sample reuse and data loss, without
  exhaustive benchmarking. Do not choose a method or tolerance for convenience,
  table size, label agreement or evaluation performance. Do not average samples
  or interpolate measurements.
- Document included streams, reference stream or grid, tolerance, direction and
  deterministic tie-breaking. For forecasting, never match future measurements.
  Prevent many-to-many multiplication and matching across recordings or gaps.
  Bound and validate the actual time spread within each output row; report the
  offset distribution and rejected matches. Keep time coordinates separate from
  observation identity.
- Temporal alignment is baseline parsing, not augmentation. Prioritize usable
  joint observations over retaining every raw sample: restrict to overlapping
  periods and discard unmatched or surplus samples as needed. Sample selection and
  downsampling for alignment are allowed even when they lose data. This rule takes
  precedence over the skeleton's raw-row preservation and exclusion restrictions.
  Define the canonical population after alignment, then split, applying the same
  alignment policy to both splits.
- Never impute targets or use labels to choose matches; after matching, apply a
  documented rule for missing or conflicting labels without inventing one.
  Document sample reuse and keep observations sharing a source sample in the same
  split.
- Report devices/sensors, clock handling, matching rules, source and aligned row
  counts, discarded samples, coverage, offsets, sample reuse and label conflicts
  per group, and explain the information lost and the resulting scope. If some
  streams cannot be aligned reliably, exclude them with concrete evidence and
  merge the compatible streams. If no defensible alignment exists for jointly
  recorded devices, raise a clear error instead of exporting per-device or stacked
  rows. Verify that the final schema and sampled rows actually combine the
  selected devices. Only datasets without jointly recorded devices may keep
  single-device observations; genuinely single-stream datasets keep their native
  structure.

For non-temporal tables, do not create artificial timestamps or impose a frequency.

## Parser specifics

- Use Pandas readers; never parse complete tables line by line.
- Skip irrelevant files with visible, specific diagnostics.
- Estimate rows and memory before large concatenations, joins, pivots, Cartesian
  expansions, resampling or dense time grids.
- Extract numeric values from strings with units only when justified; preserve
  valid numeric values without unnecessary rounding or scaling.
- Retain stable observation keys in the exports for reproducibility and split
  auditing.

## Preprocessing in `parse()`

`parse()` returns the final, model-ready table; `split()` only partitions it and
changes no values. Use only fixed steps that learn no statistics from the data:

- Type and unit conversion and evidence-based cleaning as described above.
- Categorical columns, including categorical alternative target candidates,
  become integer codes from the complete documented category list, otherwise from
  the sorted set of all observed categories; document every mapping in
  `report.md`.
- The split-driving classification candidate becomes contiguous integers starting
  at `0` in sorted label order; document the mapping. For regression, preserve
  numeric target values.
- Never impute, interpolate, average, scale, normalize, clip, select features or
  build frequency-based vocabularies from the data; later model training owns
  those steps.

Missing measurements: combine sources by exact joins first, then by bounded
nearest-time joins as described under *Time-series data*. Never fill a missing
model-input measurement with a constant, statistic, interpolation or carried-over
value. An observation whose required model-input measurement is still missing is
ineligible, as described in the skeleton's *Missing values* section. Only the
`tabular-augmentation` skill may re-admit such observations as training rows.

Every exported column must be numeric, complete and finite. Only observation key,
timestamp and file-reference columns may stay non-numeric; pass them to the
validator as `exclude_from_numeric` (they must still be complete).

## Export

Export the train and test manifests to `output_dir`. If rows reference raw
files needed to use the observations, copy them unchanged under `train/` or
`test/` and rewrite references relative to `output_dir`. Do not copy unrelated
sources or duplicate whole source tables into both splits.

## Data augmentation

Follow the system prompt's `Data augmentation` section. Only when it says
augmentation is enabled, load the `tabular-augmentation` skill after the original
split is frozen and follow it completely. Otherwise export originals only and do
not load that skill.

## Validation

Call the MCP tool `validate_tabular` (Pi: `mcp__ade_tools__validate_tabular`; OpenCode: `ade-tools_validate_tabular`)
with `run_dir=output_dir`, `target_col=split_target_col`,
`task_type="classification"` or `"regression"`, and the appropriate
`exclude_from_numeric`, `key_columns`, `group_columns`, `time_col` and
`require_chronological` arguments. It reads the exported manifests itself.
Never drop, impute or re-encode columns only to pass the checks. Fix reported
problems and repeat until `ok` is true. If the tool is unavailable, report validation as blocked;
do not claim that these checks passed.

It checks non-empty tables, unique columns, a non-constant target present in both
splits, identical columns/dtypes, numeric columns, no null/NaN/inf,
no duplicate observation or protected group across splits, contiguous integer
classes without unseen test classes and, if requested, no temporal overlap.

For determinism, rerun `parse()` and `split()` in memory and compare the
DataFrames (see *Validate* in the system prompt); do not run `process()` again.

For genuinely time-indexed tasks that require a regular grid, also pass
`expected_freq`, `expected_timezone` and `time_col` to `validate_tabular`.
The server runs the existing index and frequency checks on each split using
that time column. Do not require a regular grid for ordinary tables.

In the report additionally cover temporal processing, categorical/unit/type
handling, and which target candidates are used as model inputs and why.
