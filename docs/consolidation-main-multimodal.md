# Consolidating `main` and `Multimodal`

Branch: `consolidate/main-multimodal`, a merge commit of `Multimodal` into
`main` (merge base `322b28c`). Both branches keep their history; this branch
is where we fix what does not fit yet before merging into `main`.

## What each branch brought

| Area | `main` | `Multimodal` |
| --- | --- | --- |
| Agent artifact | `processor.py` with module-level `process(data_dir, output_dir)` (dcat-ap-hub contract) | `parser.py` with `parse()` / `split()` |
| Prompt | `prompts/data-engineer.md` (tabular only) | `prompts/skill-based/system.md` + modality and augmentation skills |
| Validation | `validation.py` imported by the agent in the sandbox | MCP validation server (`mcp_server/`), `metadata/validation.py`, isolated processor check |
| Output | `train.csv` / `test.csv` | CSV or Parquet manifests, copied assets in `train/` and `test/`, `report.md`, augmentation audit |
| Examples | 13 tabular datasets from the local catalog server, `--url` | 6 image / audio / multimodal / tabular datasets with packaged DCAT-AP records |
| Packaging | `data/` dataset folder for dcat-ap-hub, draft AI-ready record, isolated processor check, source provenance | none |
| Models | provider catalog (`providers/*.json`), `--list-models`, `scripts/sync-models`, Blablador | per-run OpenCode model pinning and response-model check |
| Sandbox | mounts `data/<data-dir-name>` (hub downloads into `data/<key>/<title>/`) | mounts only the current run directory; skills baked into images; `ffmpeg`, Pillow |
| Logs | fixed `agent.log` / `agent_transcript.md`, Pi transcript | unchanged names |

## How the conflicts were resolved

- **`parser.py` → `processor.py` everywhere.** The skill-based prompts now ask
  for `parse()`, `split()` **and** `process()`. `process()` writes the
  manifests and copies the referenced assets, so a published dataset folder is
  usable through `Dataset.process()`. Main's `float_precision="round_trip"`
  rule and the "never read the hub's sidecars" rule were ported into
  `system.md`.
- **Prompt:** the skill-based prompt is the default; `prompts/data-engineer.md`
  is removed (it imported `agentic_data_engineer.validation`, which
  `Multimodal` moved into the MCP server).
- **Pipeline:** main's flow (prepare → agent → scratch → Croissant → copy
  source data → package → processor check → provenance) with `Multimodal`'s
  output format, augmentation audit and per-example guidance. Scratch handling
  keeps `report.md`, `augmentation*.{csv,png}` and the `train/` / `test/` asset
  folders. Provenance additionally records `options` (format, augmentation) and
  the optional agent files.
- **Sandbox:** both mounts combined. Compose files take `DATA_DIR_NAME` (main)
  and `ADE_RUN_DIR` (Multimodal). `scripts/opencode start <key> <run-dir>
  [data-dir-name]`, `scripts/pi run <key> <data-dir-name> <request-file>`. The
  OpenCode harness starts the sandbox per run (Multimodal) and passes the data
  folder name (main).
- **Models:** main's provider catalog is the source of truth; the Docker model
  configs were regenerated with `scripts/sync-models`. `opencode.json` keeps
  Multimodal's `skills`, `mcp` and `skill` permission entries (sync-models
  preserves non-model keys). OpenCode's default is main's
  `kit/kit.deepseek-v4-flash`, not Multimodal's `mimo-v2.6-flash-free`.
- **Examples:** union of both lists (19). Multimodal keys with spaces were
  renamed to filesystem-safe keys, as main validates keys:
  `Vale - Semantic Terrain Segmentation` → `vale-semantic-terrain-segmentation`,
  `Workpieces image dataset` → `workpieces-image-dataset`.
- **Retriever:** one class for all three cases: configured local folder,
  packaged metadata (`metadata_resource`, with reuse of an earlier download),
  or URL. The record sidecar name is dcat-ap-hub's `dcat-ap-metadata.jsonld`
  (Multimodal used `dcat-metadata.jsonld`).
- **Agent runtime:** one requirements file (`docker/processor/requirements.txt`)
  for both agent images and the processor check, now including Pillow; the
  processor image also gets `ffmpeg`.
- **Dependencies:** no `opencode` extra any more (main); `kagglehub` and
  `pandas-stubs` added (Multimodal). `uv.lock` regenerated.

## Open decisions

1. ~~**Augmentation vs. `process()`.**~~ **Decided (option B):** `process()`
   writes the canonical split; with `--augment` the agent adds
   `augment.py`, built only from the new `ade_augment` library, which writes
   `train_augmented.<fmt>` and `augmentation.csv`. The processor check covers
   both steps. The dcat-ap-hub side is tracked in
   [dcat-ap-hub-interface.md](dcat-ap-hub-interface.md).
2. ~~**Parquet and dcat-ap-hub.**~~ **Decided:** keep Parquet; the hub must
   accept Parquet splits (required change in
   [dcat-ap-hub-interface.md](dcat-ap-hub-interface.md) §2).
3. ~~**Copying source data.**~~ **Decided:** the raw data is no longer copied.
   `<run>/data/` holds only the new files (record, `processor.py`,
   `augment.py`, `ade_augment/`); provenance records the raw files in place;
   the processor check combines raw + package with hard links.
4. ~~**Pi and the MCP server.**~~ **Done:** Pi reaches the MCP tools through
   its `ade-tools` extension (Pi has no built-in MCP). The host replays the
   agent's last call of each validator (read from the session; `validation.json`
   was dropped) after every run and hands
   failures back to the agent session (`--feedback-rounds`, default 2).
5. ~~**Default model.**~~ **Decided:** `kit/kit.deepseek-v4-flash` for both
   harnesses; `--provider opencode` defaults to `mimo-v2.6-flash-free`.
6. ~~**Pillow pin.**~~ Pinned to `pillow==12.3.0` (needed for byte-identical
   augmented images).
7. ~~**Naming leftovers.**~~ `parser_validation.py` was removed: nothing
   imported it, the sandbox cannot, and the isolated processor check covers
   determinism. (`image_preview.py` was removed too;
   `ade_augment.image.write_preview` replaces it.)
8. ~~**Harness versions.**~~ Pi 1.6.1 (built-in MCP) and OpenCode 1.19.6;
   OpenCode 2 deferred (see [opencode-v2.md](opencode-v2.md)).
9. **Default harness wording.** Main's README said Pi was the default; the
   code default is OpenCode. The merged README says OpenCode.
10. **Media assets in the run folder.** Decided for now: `process()` keeps
    copying every referenced asset into `train/` and `test/`, so a run folder
    is self-contained and the validators and dcat-ap-hub work unchanged. Cost:
    each media run holds a full copy (1.1 GB for `bearing`). Revisit later with
    manifests that point to the raw files instead (needs changes in the
    validators, the skills and the hub interface).

## Migration notes

- Local data of renamed examples: move `data/Workpieces image dataset/` to
  `data/workpieces-image-dataset/Workpieces image dataset/` (and likewise for
  Vale) so the earlier download is reused, or run with `--force-download`.
- Old run folders contain `parser.py`; new runs produce `processor.py`.
- Start the MCP server (`./scripts/mcp start`) before OpenCode runs.

## Verified so far

- `uv run python -m unittest discover -s tests`: 91 tests pass, 4 Docker
  integration tests skipped (`ADE_DOCKER_TESTS=1` runs them).
- `uv run --project mcp_server python -m unittest discover -s mcp_server/tests`:
  106 tests pass.
- Compose files parse; launcher scripts pass `sh -n`; the composed system
  prompt has no unresolved placeholders for CSV/Parquet × with/without
  augmentation.

Not yet verified: a real end-to-end agent run (tabular and non-tabular), the
Docker processor check with copied media assets, and the Docker image builds.
