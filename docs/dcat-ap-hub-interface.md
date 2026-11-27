# dcat-ap-hub interface for Agentic Data Engineer outputs

Living document. It records what dcat-ap-hub must support so that a dataset
package produced by Agentic Data Engineer (ADE) can be **processed**,
**augmented** and **loaded** by anyone who downloads it. ADE defines the
target; dcat-ap-hub is adapted to it separately. Each section ends with the
gap between this target and dcat-ap-hub today.

Status legend: **ADE** = implemented on the ADE side; **hub: done / gap** =
state of dcat-ap-hub (checked against the local checkout `../dcat-ap-hub`).

## 1. The dataset package

The package is a set of files at the top level of the run folder
`output/<key>/runs/<run>/`, not a folder of its own. It holds **only the new
files**; the raw files are not copied. The record describes the AI-ready
dataset only and references the raw dataset by URI (`prov:wasDerivedFrom` and
`dct:source`); the raw files are the raw record's distributions, not this
record's (§6):

```text
<run>/
├── dcat-ap-metadata.jsonld                  # record of the AI-ready dataset
├── processor.py                             # required: process(data_dir, output_dir)
├── augment.py                               # optional: augment(split_dir)
└── ade_augment/                             # vendored library, only with augment.py
```

A consumer downloads the files the record links to (processor, augmenter,
Croissant, provenance), each by its own URL, and puts the processor and
augmenter next to the raw files; how the run folder is laid out on the host
does not matter to it. The run folder is published as a whole (S3, see
`docs/publish-to-s3.md`): these files, `croissant.json`, `provenance.jsonld`,
`report.md` and, if hosted, the exports. Every URL in the metadata is a placeholder below
`https://ade.invalid/run/` + run-relative path (files) or `https://ade.invalid/dataset`
(the dataset URI); the upload replaces them.

- **hub: gap** — **follow `prov:wasDerivedFrom` to download the raw data.**
  Today `download()` takes every `dcat:Distribution` in the record as data,
  so with the new record it fetches the package's own files (Croissant,
  provenance, the processor) but no raw files. Needed: when the dataset has
  a processor and `prov:wasDerivedFrom` (or `dct:source`), fetch that record
  (catalog URI, content negotiation for JSON-LD) and download its
  distributions into the same dataset folder, then the package files. The
  hub contract test (`tests/test_hub_contract.py`) does this by hand today.
- **hub: gap** — files in the record are not data: the Croissant and
  provenance distributions (`dct:conformsTo` Croissant / PROV-O) and the
  `foaf:page` report should be downloaded as metadata, not passed to the
  processor as raw files.

The *dataset folder* a processor sees is this package plus the raw files
(possibly in sub-folders), as dcat-ap-hub downloads them. ADE builds exactly
that folder for its check, from hard links. Running it writes into
`<dataset folder>/processed/` (the *split directory*):

```text
processed/
├── train.<fmt>  test.<fmt>                  # canonical split, fmt = csv | parquet
├── train/  test/                            # model-input / annotation assets, if any
├── train_augmented.<fmt>                    # only after augment()
├── augmentation.csv                         # only after augment()
└── train/augmented/                         # augmented assets, only after augment()
```

- **ADE:** done (packaging without raw files, `processor.py`, `augment.py`,
  `ade_augment/`).
- **hub: gap** — the hub knows only `processor.py` and `train.csv`/`test.csv`.
- **hub: gap** — `Dataset.from_directory(<package>)` on a local package (no raw
  files yet) does not download the record's distributions into it;
  `download()` skips because the folder exists. Needed: download missing
  distributions into a local package folder (published packages already work via
  `Dataset.from_url`).

- **hub: gap** — `Dataset.from_file(path).download()` writes the record's
  absolute local path into `dcat-ap-sources.json` (`"record": "/Users/…"`).
  ADE rewrites it to the dataset URL (`record_file` keeps the package-relative
  name), because the agent reads this sidecar and the host path ended up in the
  logs. The hub should store a relative path or the record URL.

## 2. Processing: `process(data_dir, output_dir)`

Contract (unchanged from today's hub, generalized):

- Module-level function in `processor.py`; no class form needed for ADE
  packages.
- `data_dir` is the dataset folder (raw files + package files); `output_dir`
  is `data_dir/processed`. ADE's check mounts `data_dir` read-only and only
  `processed/` writable.
- Writes `train.<fmt>` and `test.<fmt>` and copies every asset the manifests
  reference into `output_dir`, at the paths the manifests name (relative to
  `output_dir`, POSIX).
- Deterministic: ADE re-runs it in an isolated container (no network,
  read-only except the package) and requires byte-identical manifests.
- Runtime: Python 3 with the packages in ADE's
  `docker/processor/requirements.txt` (numpy, pandas, pyarrow, scikit-learn,
  openpyxl, Pillow). The record should name this environment (see §6).

Needed in dcat-ap-hub:

| Need | hub today |
| --- | --- |
| Accept `train.parquet`/`test.parquet` as a complete split (ADE writes Parquet with `--output-format parquet`) | **gap, required**: `SPLIT_FILES = ("train.csv", "test.csv")` is fixed in `find_existing_processed_path` and `run_processing_pipeline`, so Parquet packages cannot be processed by the hub today |
| Treat `train/`, `test/` asset folders as part of the processed output | **gap**: only the two files are checked |
| Know the split format without guessing | **gap**: propose a record property (§6) or "exactly one of csv/parquet present" |
| Run `processor.py` with the package folder importable (`sys.path`) | **gap**: loaded by file path only; harmless for `processor.py`, required for `augment.py` (§3) |

## 3. Augmentation: `augment(split_dir)`

Present only when the run used `--augment`. Without the flag the
package has no `augment.py` and no `ade_augment/`.

Contract:

- Module-level function in `augment.py`: `augment(split_dir: Path) -> None`.
- Runs **after** `process()` on its output directory and only adds files:
  `train_augmented.<fmt>`, `augmentation.csv`, `train/augmented/…`. It never
  changes `train.<fmt>`, `test.<fmt>` or existing assets.
- `train_augmented.<fmt>` = all rows of `train.<fmt>` (CSV: byte-identical
  prefix) followed by the augmented rows, same columns.
- Built only from the `ade_augment` library: ADE rejects any `augment.py`
  that imports anything except `pathlib` and `ade_augment`, or uses anything
  but `Augmenter(...)`, `aug.apply(...)` and `aug.write()` (static check, the
  code is never executed on the host).
- Deterministic: per-variant seeds derive from one recorded seed; ADE re-runs
  `process()` + `augment()` in isolation and requires byte-identical
  `train_augmented.<fmt>` and `augmentation.csv`.
- `ade_augment` is vendored into the package; `augment.py` needs the package
  folder on `sys.path` to import it.

Methods (ade_augment 0.2.0): image flips, brightness, contrast, rotation,
noise, blur; audio noise, gain, time shift, pitch shift, time stretch, reverb,
waveform Mixup; spectrogram time/frequency masks, time warp, Mixup; tabular
additive/multiplicative noise, SMOTE, Borderline-SMOTE, ADASYN, SMOTENC,
SMOTEN, random oversampling, smoothed bootstrap, temporal interpolation.
Pitch shift, time stretch and reverb are implemented in the library (numpy
phase vocoder, FFT resampling and convolution), not taken from librosa or
ffmpeg, so they travel with the package.

Reproducibility guarantee: byte-identical in the pinned runtime
(`docker/processor/requirements.txt`). Verified across macOS (host) and Linux
(container) for all method families; float-heavy methods could in rare cases
differ by one sample/pixel on other CPUs or numpy builds, so a hub that wants
to verify hashes should use the same runtime.

`augmentation.csv` schema (written by the library, one row per variant):

| column | meaning |
| --- | --- |
| `row_index` | 0-based row of the variant in `train_augmented.<fmt>` |
| `parent_row_indices` | JSON list of 0-based rows in `train.<fmt>` |
| `technique` | library method name, e.g. `image.horizontal_flip` |
| `call` | index of the `aug.apply(...)` call that produced it |
| `variant` | variant number per parent (or per sample for set methods) |
| `seed` | per-variant seed |
| `parameters` | JSON object of the realized parameters |
| `file_name` | new asset path (file-backed modalities), else empty |
| `parent_file_names` | JSON list of parent asset paths, else `[]` |
| `parent_sha256` | JSON list of parent file / row hashes |
| `sha256` | hash of the variant file / row |

Needed in dcat-ap-hub:

| Need | hub today |
| --- | --- |
| Discover `augment.py` from the record (own profile, §6) | **gap** |
| `Dataset.augment()` or `Dataset.process(augment=True)` running `augment(processed_dir)` with the package folder on `sys.path` | **gap** |
| Treat augmentation as opt-in: plain `process()` never augments | **gap** (nothing to do until augment exists) |

## 4. Loading

What a consumer needs after processing:

- `train`, `test` and, if requested and available, `train_augmented` as
  DataFrames.
- File columns are named `<modality>_file_name` (`image_file_name`,
  `audio_file_name`, `document_file_name`, …) and hold paths relative to the
  split directory, a scalar or a list of paths. The loader should resolve
  them to absolute paths (optionally).
- List cells: CSV stores Python list literals (parse with
  `ast.literal_eval`); Parquet stores native list columns.
- Target columns and their meaning come from `croissant.json` / the report,
  not from the manifest.

Proposed API:

```python
ds = Dataset.from_directory(".../data")
ds.process()                      # canonical split
ds.augment()                      # optional, needs augment.py
train = ds.load_split("train", augmented=False, resolve_paths=True)
```

| Need | hub today |
| --- | --- |
| `load_split(split, augmented=…)` reading CSV or Parquet | **gap** (returns a `FileCollection`) |
| Parse CSV list literals safely | **gap** |
| Resolve `*_file_name` columns | **gap** |

## 5. Metadata the run provides

- `croissant.json` (run folder): name, description and URL of the AI-ready
  dataset; `train.<fmt>` and `test.<fmt>` as `cr:FileObject` (with record
  sets) and every asset folder below `train/`/`test/` as a `cr:FileSet` (one
  per file type, `includes` relative to `croissant.json`). Validated with
  mlcroissant while the paths are local; then `contentUrl` becomes a
  placeholder URL. Augmented data is **not** described yet.
- `provenance.jsonld` (PROV-O JSON-LD, replaces `provenance.json` and
  `source_files.json`): the activity (times, options, every host-check round,
  processor check, failed downloads as `@json` literals), the agents
  (software, harness with run/message id, model, metadata generator,
  processor checker), one `prov:Entity` per run file (SHA-256, producer) and
  one per raw file (SHA-256, `dct:isPartOf` the raw dataset,
  `prov:wasDerivedFrom` its download URL).
- `report.md`: the agent's decisions (task, targets, split, augmentation);
  the record's `foaf:page`.

## 6. Record (`dcat-ap-metadata.jsonld`)

ADE builds the record itself (`agentic_data_engineer.publication`; the hub's
`ai_ready_record()` is no longer used, because it copied the raw identifiers,
landing page, quality scores and distributions):

| Node | Content |
| --- | --- |
| dataset `https://ade.invalid/dataset` | own title (" (AI-ready)") and description, the raw record's keywords, themes, license, access rights and creators (with their nodes), `dct:issued`, `dcat:version`, `dct:source` + `prov:wasDerivedFrom` the raw dataset URI, `prov:wasGeneratedBy` `#activity`, `foaf:page` the report |
| `#processor` | `rdfs:Resource`, `dct:conformsTo …/vocab/Processor`, placeholder `dcat:downloadURL`, SHA-256 |
| `#augmenter`, `#augmentation-library` | as below, only with augmentation |
| `#croissant`, `#provenance` | `dcat:Distribution`s, `dct:conformsTo` Croissant 1.1 / PROV-O, no checksum (rewritten at upload) |
| `#activity` | `prov:Activity`: start/end, `prov:used` the raw dataset, a one-sentence account of the checks, `prov:wasAssociatedWith` `#software`, `#harness`, `#model` (`prov:SoftwareAgent`s) |

- **hub: gap** — the parser takes the first `dcat:Dataset` and every
  distribution in the graph; it must also understand `dct:source`, and the
  processor could later become a distribution with the Processor profile
  instead of an `rdfs:Resource`.

Proposed additions:

| Resource / property | Purpose | hub today |
| --- | --- | --- |
| `#augmenter`, `dct:conformsTo …/vocab/Augmenter`, `dct:relation` from the dataset | discover `augment.py` | **gap** (`add_augmenter()` needed) |
| `#augmentation-library`, `dct:conformsTo …/vocab/AugmentationLibrary`, `dcat:version` | the vendored library and its version | **gap** |
| split format, e.g. `hammerhai:splitFormat "csv"` | tell the loader which manifests to read | **gap** |
| runtime requirements, e.g. a `requirements.txt` resource | reproduce the processor environment | **gap** |

## 7. Change log

- 2026-11-27: the record describes the AI-ready dataset only (no raw
  distributions, identifiers, landing page or quality scores) and references
  the raw dataset by URI; placeholder URLs for S3 hosting; `provenance.jsonld`
  (PROV-O) replaces `provenance.json` and `source_files.json`; Croissant gets
  `cr:FileSet`s for asset folders. New hub gap: follow `prov:wasDerivedFrom`
  to download the raw data (§1).

- 2026-11-26: noted the absolute record path in `dcat-ap-sources.json` (§1).

- 2026-11-26: ade_augment 0.2.0: Borderline-SMOTE, ADASYN, SMOTENC, SMOTEN,
  pitch shift, time stretch, reverb, time warp, waveform/spectrogram Mixup.
  Set methods can write assets. The package no longer contains raw files;
  Parquet support is a required hub change. CLI flag renamed to `--augment`.
- 2026-11-26: ADE side implemented: `ade_augment` 0.1.0, static check of
  `augment.py`, packaging (`augment.py`, `ade_augment/`, `#augmenter` and
  `#augmentation-library` in the draft record), two-step processor check.
  Found while verifying: numpy builds differ in the last floating-point bit
  between macOS and Linux, so the library draws random scalars from integer
  bits and rounds generated/recorded floats to 10 significant digits. A hub
  that re-runs `augment()` must use the same pinned package versions.
- 2026-11-26: first version. `augment(split_dir)`, the `ade_augment` library,
  `train_augmented.<fmt>` and the `augmentation.csv` schema defined on the
  ADE side.
