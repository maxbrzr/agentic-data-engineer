# Merge of `main` and `Multimodal`

`main` and `Multimodal` had diverged: `main` worked on demo examples,
packaging for dcat-ap-hub, provenance and the provider catalog; `Multimodal`
on further modalities, skill-based prompts, the MCP validation server and
augmentation. They were combined on `consolidate/main-multimodal` (a merge
commit of `Multimodal` into `main`, merge base `322b28c`), reworked there and
merged back into `main` on 2026-11-27 (`a9f3ee1`).

## What each branch brought

| Area | `main` | `Multimodal` |
| --- | --- | --- |
| Agent artifact | `processor.py` with module-level `process(data_dir, output_dir)` (dcat-ap-hub contract) | `parser.py` with `parse()` / `split()` |
| Prompt | `prompts/data-engineer.md` (tabular only) | `prompts/skill-based/system.md` + modality and augmentation skills |
| Validation | `validation.py` imported by the agent in the sandbox | MCP validation server (`mcp_server/`), Croissant validation on the host |
| Output | `train.csv` / `test.csv` | CSV or Parquet manifests, copied assets in `train/` and `test/`, `report.md`, augmentation audit |
| Examples | 13 tabular datasets from the local catalog server, `--url` | 6 image / audio / multimodal / tabular datasets with packaged DCAT-AP records |
| Packaging | dataset folder for dcat-ap-hub, draft AI-ready record, isolated processor check, source provenance | none |
| Models | provider catalog (`providers/*.json`), `--list-models`, `scripts/sync-models`, Blablador | per-run OpenCode model pinning and response-model check |
| Sandbox | mounts the dataset's data folder | mounts only the current run folder; skills baked into the images |

## Where things ended up

**Agent and prompts**
- One prompt set in `prompts/` (`system.md`, `augmentation.md`,
  `output-format/`, `skills/`); the agent loads its modality skill itself.
- The agent writes `processor.py` (`parse()`, `split()`, `process()`),
  `train`/`test` manifests with their assets, and `report.md`; with
  `--augment` also `augment.py`, built only from the `ade_augment` library.
- Multimodal time series: one manifest row per observation, one series file
  per observation in `<split>/series/` (`series_file_name`).
- Leakage: setpoints of a controlled factor (and measurements tracking them)
  are leakage; a per-stream leakage probe is part of *Validate*.

**Harnesses and sandbox**
- OpenCode 1.19.6 (default) and Pi 1.6.1 with built-in MCP; default model
  `kit/kit.deepseek-v4-flash` for both. OpenCode 2 is deferred
  ([opencode-v2.md](opencode-v2.md)).
- Containers start and stop with each run. The agent sees neutral
  `/workspace/...` paths only; the dataset is read-only, the run folder and
  `/tmp` are writable.

**Host checks** (after the agent reports completion; failures go back into
the same session, `--feedback-rounds`, default 2)
- The agent's last call of each MCP validator, read from the session
  (`validate_tabular`, `validate_image`, `validate_audio`,
  `validate_series`, `validate_augmentation`), plus `check_split_manifests`.
  The manifest's file columns decide which validators are required.
- `report.md` sections, the static check of `augment.py`.
- An isolated re-run of `process()` (and `augment()`) in a container without
  network; every manifest and every file below `train/` and `test/` must be
  byte-identical.

**Run folder and metadata**
- Flat layout: `processor.py`, `dcat-ap-metadata.jsonld`, `croissant.json`,
  `provenance.jsonld`, `report.md`, the exports, `agent.log`,
  `transcript.md` (plus `augment.py` and `ade_augment/` with `--augment`).
  Raw data is never copied into a run.
- The DCAT-AP record describes the AI-ready dataset only and references the
  raw dataset by URI; `provenance.jsonld` is PROV-O; Croissant describes asset
  folders as `FileSet`s. Hosting-dependent URLs are `ade.invalid` placeholders
  for the S3 upload.

## Still open

- **dcat-ap-hub changes** (follow `prov:wasDerivedFrom` to the raw data,
  Parquet, augmentation and loading APIs, …):
  [dcat-ap-hub-interface.md](dcat-ap-hub-interface.md).
- **S3 upload** (`ade publish`): [publish-to-s3.md](publish-to-s3.md).
- **Media assets in the run folder:** `process()` copies every referenced
  asset into `train/` and `test/` (1.1 GB for `bearing`). Kept for now;
  revisit with manifests that point to the raw files (needs changes in the
  validators, the skills and the hub interface).
- **Leakage beyond the prompt:** a host-side leakage probe (MCP tool) would
  not depend on the model following the rule.
- Further ideas: [ideas.md](ideas.md).

## Migration notes

- Run folders from before the merge differ: `parser.py` instead of
  `processor.py`; `data/` or `package/` sub-folders; `provenance.json` and
  `source_files.json` instead of `provenance.jsonld`; `validation.json`;
  `agent_transcript.md` instead of `transcript.md`. They are not read again.
- Local data of renamed examples: move `data/Workpieces image dataset/` to
  `data/workpieces-image-dataset/Workpieces image dataset/` (and likewise for
  Vale) so the earlier download is reused, or run with `--force-download`.
- An MCP server started before the merge lacks `validate_series`; the CLI
  stops with the restart command (`./scripts/mcp stop && ./scripts/mcp start`).

## Verified at the merge

- Unit tests (143, 9 Docker tests skipped without `ADE_DOCKER_TESTS=1`),
  MCP server tests (121) and the Docker processor-check tests pass; both agent
  images build.
- Live runs: `bearing` with OpenCode and with Pi, `copper-rings-insertion-attempts`
  with Pi (per-observation series files, all host checks on the first
  round). The leakage rule above came out of the last copper-rings run and
  has not been exercised live yet.
