# Agentic Data Engineer

Agentic Data Engineer turns raw datasets (tabular, image, audio, document and
multimodal) into reproducible, ML-ready outputs. An agent inspects the data, chooses a task and leakage-aware split,
creates a reusable processor, and exports validated train/test data. The pipeline
then generates ML Croissant metadata and provenance.

OpenCode is the default agent harness. Pi is available as an alternative. Both
run in restricted Docker containers; no agent GUI is required.

The current version supports configured local-backed DCAT-AP examples and
direct DCAT-AP dataset URLs. Catalogue discovery and publishing are not
implemented yet:

- dataset discovery through the Piveau REST API;
- uploading or registering results with Piveau;
- data integration across datasets.

> **Consolidation branch.** This branch merges `main` (demo examples,
> processor/dcat-ap-hub packaging, provenance, provider catalog) with
> `Multimodal` (modality skills, MCP validation server, augmentation, Parquet
> output). Open decisions are tracked in
> [docs/consolidation-main-multimodal.md](docs/consolidation-main-multimodal.md).

## Prompts

The default prompt is `prompts/skill-based/system.md`: a shared system skeleton
from which the agent loads one modality skill (`tabular`, `image`, `audio`,
`document`, `multimodal`) and, with `--augment`, an augmentation
skill. See [prompts/skill-based/README.md](prompts/skill-based/README.md).

`--output-format csv|parquet` (default `csv`) selects the manifest format
(`train.csv`/`test.csv` or `train.parquet`/`test.parquet`). dcat-ap-hub
currently processes CSV splits only, so packaged Parquet runs cannot yet be
re-processed with `Dataset.process()`.

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and Docker
Desktop with Compose.

Install (both harnesses are included):

```bash
uv sync
```

List or run an example:

```bash
uv run agentic-data-engineer --list-examples
uv run agentic-data-engineer --list-models
uv run agentic-data-engineer --example machine-failure
uv run agentic-data-engineer --harness pi \
  --example predictive-maintenance-engine-data \
  --provider kit
```

The examples are 13 datasets from Kaggle, Hugging Face, Zenodo, and DaRUS
(`--list-examples`). Their records come from the harvesting scripts' local
catalog server, which serves the repaired catalogs until they are uploaded to
data.hammerhai.eu. Start it first, in `harvesting-scripts`:

```bash
uv run harvest serve --port 8000
```

dcat-ap-hub then downloads each example from its source portal into
`data/<key>/` on its first run and reuses it afterwards. Set `ADE_CATALOG_URL`
to use another server.

Six further examples cover non-tabular and multimodal data. Their DCAT-AP
records ship with the package (`src/agentic_data_engineer/retrieval/metadata/`),
so they need no catalog server:

| Example key | Data / task |
| --- | --- |
| `copper-rings-insertion-attempts` | Multimodal: RGB images, robot pose and force/torque data (Zenodo) |
| `machine-predictive-maintenance-classification` | Simple CSV, machine failure classification |
| `workpieces-image-dataset` | Image classification, workpiece surface defects (Zenodo) |
| `vale-semantic-terrain-segmentation` | Image segmentation |
| `printed-paper-scratches` | Printed-paper image defects |
| `bearing` | Audio anomaly detection |

An earlier download below `data/<key>/` (a folder holding
`dcat-ap-metadata.jsonld`) is reused instead of downloading again.

Each dataset is downloaded and checked before the agent sandbox starts; a
dataset the pipeline cannot use, such as one whose record has no license,
fails with a one-line error, and with `--all` the remaining datasets still run.

Run an arbitrary DCAT-AP dataset URL:

```bash
uv run agentic-data-engineer \
  --url 'https://catalog.example.org/dataset/example' \
  --provider kit
```

The URL must be absolute and use HTTP or HTTPS. The pipeline derives a stable
`url-<hash>` key for its `data/` and `output/` directories. The URL must resolve
to a dataset supported by `dcat-ap-hub`, and its downloaded metadata must
contain the fields required for Croissant generation.

Start the MCP validation server once (see [MCP validation server](#mcp-validation-server)):

```bash
./scripts/mcp start
```

OpenCode is selected by default (`--harness pi` switches). Both harnesses default to
`kit/kit.deepseek-v4-flash` (requires `KIT_TOOLBOX_API_KEY`); `--provider opencode`
selects the free `mimo-v2.6-flash-free` without an API key. The CLI builds the container,
mounts the selected dataset, and checks the sandbox automatically. Diagnostic
commands are available through `./scripts/opencode`.

## Use GWDG and select a model

Create the ignored credentials file:

```bash
cp .env.example .env
```

Add your GWDG SAIA key to `.env`:

```dotenv
SAIA_API_KEY=your-current-api-key
```

Select GWDG and a model when running the pipeline:

```bash
uv run agentic-data-engineer \
  --example machine-failure \
  --provider gwdg \
  --model glm-5.3-flash
```

Run `uv run agentic-data-engineer --list-models` for the supported models, and
see [Update provider models](#update-provider-models) to change them.

You can also export `AGENT_MODEL_PROVIDER` and `AGENT_MODEL_ID` in your shell.
The API key remains in the ignored `.env` file and is injected into the
container at runtime.

## Use the KIT KI-Toolbox

KIT students can use the KI-Toolbox after completing the required ILIAS course
and signing in once at <https://ki-toolbox.scc.kit.edu>. Generate a personal
API key under `Settings > Accounts > API Key`, then add it to the ignored
`.env` file:

```dotenv
KIT_TOOLBOX_API_KEY=your-current-api-key
```

The `kit` provider intentionally exposes only the local KIT-hosted models that
the SCC currently lists without per-token charges. Consult the
[SCC model table](https://www.scc.kit.edu/dienste/ki-toolbox.php#KI-Modelle)
for the authoritative current list:

- `kit.mistral-small-4-119b-a8b`
- `kit.deepseek-v4-flash`
- `kit.glm-5.3-flash`

Run one of them with either harness:

```bash
uv run agentic-data-engineer \
  --example machine-failure \
  --provider kit \
  --model kit.glm-5.3-flash

uv run agentic-data-engineer \
  --harness pi \
  --example machine-failure \
  --provider kit \
  --model kit.glm-5.3-flash
```

`kit.deepseek-v4-flash` is selected by default when `--provider kit` is used
without an explicit `--model`. `kit.glm-5.3-flash` answers too slowly for
long agent sessions: its requests regularly exceed the 5-minute request timeout.

KIT changes the available models over time. Check the SCC model table if a
configured model ID stops working; the older ZML model overview is no longer
maintained.

## Use Helmholtz Blablador

[Blablador](https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/)
is the Helmholtz LLM service at Jülich. Create a personal access token with the
`read_user` scope on [Helmholtz Codebase](https://codebase.helmholtz.cloud/-/user_settings/personal_access_tokens)
(log in with your university account; tokens last at most one year) and add it
to `.env`:

```dotenv
BLABLADOR_API_KEY=your-token
```

The catalog lists Blablador's stable aliases, which keep working when the
models behind them change:

- `alias-code` (default): Qwen3.8 27B, 262k context, trained for code
- `alias-fast`: GPT-OSS 120B, high throughput
- `alias-large`: Qwen3.8 Flash Next, balance of accuracy and speed
- `alias-huge`: MiniMax M2.7, best quality but slow and the strictest rate limit

```bash
uv run agentic-data-engineer \
  --example machine-failure \
  --provider blablador \
  --model alias-code
```

Experimental aliases (e.g. `alias-deepseek-v4-flash-0731`) come and go without
notice and are left out; `scripts/sync-models --check-live` lists them. External
users are rate-limited per alias (e.g. 40 requests per minute for `alias-code`);
throttled requests get HTTP 429.

## Update provider models

Each provider is defined in one file under
[`src/agentic_data_engineer/providers/`](src/agentic_data_engineer/providers/):
`blablador.json`, `gwdg.json`, `kit.json`, and `opencode.json`. Each file holds the endpoint, the
API-key variable, the supported harnesses, the default model, the model list,
and `ignore`: model-ID prefixes deliberately left out, such as external or
non-chat models. The CLI choices, `--list-models`, and both Docker harness
configs are derived from these files.

When a provider changes its models:

```bash
scripts/sync-models --check-live   # compare with each provider's /models endpoint
# edit src/agentic_data_engineer/providers/<provider>.json
scripts/sync-models                # regenerate docker/opencode/opencode.json and docker/pi/models.json
```

Do not edit the two Docker configs' model sections by hand; the test suite
fails when they drift from the provider files.

## Pi harness

OpenCode is the default; pass `--harness pi` to use Pi instead. Pi is installed
inside its Docker image, so it needs no host installation or daemon:

```bash
uv run agentic-data-engineer \
  --harness pi \
  --example machine-failure \
  --provider gwdg \
  --model glm-5.3-flash
```

Pi starts a disposable container for each turn and stores its session in the
run directory. Pi has no built-in MCP support, so the extension
`docker/pi/extensions/ade-tools.ts` lists the MCP server's tools at startup and
registers them as Pi tools with the same names (`check_split_manifests`,
`validate_tabular`, ...).

## Optional data augmentation

> Do not use `--augment` for document (PDF/plain-text) or multimodal
> datasets: there is no augmentation skill for them yet, so the agent exports
> originals only and the host rejects the run because `augmentation.csv` is
> missing.

Augmentation is disabled by default. The augmentation subprompt is
`prompts/skill-based/augmentation.md`, next to the main prompt. With
`--augment`, the loader inserts it at the `{{DATA_AUGMENTATION}}`
placeholder of the system prompt; the agent then loads the augmentation skill of
the selected modality. Without the flag, an explicit no-augmentation instruction
is inserted.

Only training data is augmented, and only through code: the agent writes
`augment.py` with a module-level `augment(split_dir)` that may use nothing but
the `ade_augment` library (`src/ade_augment/`):

```python
from ade_augment import Augmenter, image

SEED = 42


def augment(split_dir):
    aug = Augmenter(split_dir, seed=SEED, target="label")
    aug.apply(image.horizontal_flip)
    aug.apply(image.brightness, copies=2, where={"label": "scratch"}, factor=[0.8, 1.2])
    aug.write()
```

The library seeds every variant from `SEED`, names files, keeps targets and
writes `train_augmented.<fmt>` (all original rows, then the variants),
`augmentation.csv` (lineage, realized parameters, hashes) and
`train/augmented/`. `train.<fmt>` stays the canonical split. The host checks
`augment.py` statically (no other imports, loops or file access), ships it with
a copy of the library in `data/`, and re-runs `process()` + `augment()` in the
isolated container, requiring byte-identical `train_augmented.<fmt>` and
`augmentation.csv`. Available methods:

- image: flips, brightness, contrast, small rotation, noise, blur;
- audio (WAV): noise, gain, time shift, pitch shift, time stretch, reverb
  (seeded synthetic RIR), same-class Mixup; spectrograms (`.npy`): time and
  frequency masks, time warping, same-class Mixup;
- tabular: additive/multiplicative noise, SMOTE, Borderline-SMOTE, ADASYN,
  SMOTENC, SMOTEN, random oversampling, smoothed bootstrap, temporal
  interpolation.

Pitch shift, time stretch and reverb are implemented in the library itself
(numpy phase vocoder, FFT resampling and convolution) rather than taken from
librosa/ffmpeg, so they ship with the dataset and reproduce exactly.

Add `--test` to print the fully composed system prompt before the run. The
pipeline still executes normally; this is not a dry run.

## Pipeline

```text
configured example
    → dcat-ap-hub retrieval
    → DCAT metadata preflight
    → OpenCode or Pi agent
    → processor.py + train/test manifests (CSV or Parquet) + report.md
      (agent validates via MCP tools)
    → Croissant Baker
    → dataset package (data/ for dcat-ap-hub)
    → isolated processor check
    → croissant.json + provenance.json
```

The agent infers the task, target, preprocessing, and split from sampled data,
then writes and validates the artifacts. Retrieval, orchestration, Croissant
generation, and provenance run on the host; the agent harness, the MCP
validation server and the processor check run in Docker. A common interface keeps the pipeline independent of harness and model.

## Sandbox

The agent container receives:

- `data/<example>/` as read-only;
- only the current run directory `output/<example>/runs/<run>/` as writable,
  so earlier runs are not visible to the agent;
- an otherwise read-only container filesystem and isolated temporary storage;
- network access only as required for provider calls.

It runs as a non-root user with Linux capabilities dropped,
`no-new-privileges` enabled, and no Docker socket. Startup checks fail if the
raw data is writable or the output directory is not writable. Other datasets
and their outputs are outside the writable boundary.

OpenCode runs as a local service that the harness restarts for every run with
that run's directory mounted
(`./scripts/opencode start <example> <run-dir> [data-dir-name]`); Pi runs as a
disposable one-shot container per turn.

After the agent, the pipeline re-runs `processor.py` (and `augment.py`) in a
separate one-shot container (`compose.processor.yml`): no network and the same
Python packages as the agents (`docker/processor/requirements.txt`). The raw
files and the run's `data/` package are combined into one temporary dataset
folder of hard links (no copy), mounted read-only; only its `processed/`
folder is writable. It calls `process(data_dir, data_dir/processed)` exactly as
dcat-ap-hub does and rejects the run unless the manifests are byte-identical
to the agent's exports. Generated code never runs on the host.

## Outputs

Each run has a unique provider/model-qualified directory, so runs never
overwrite one another:

```text
output/<example>/runs/<timestamp>__<provider>__<model>__<run-id>/
├── processor.py
├── train.csv / train.parquet
├── test.csv / test.parquet
├── train/ test/           # copied images, audio or documents, if any
├── report.md              # written by the agent
├── validation.json        # the agent's validator calls, replayed by the host
├── augment.py             # only with --augment
├── train_augmented.csv / .parquet  # only with --augment
├── augmentation.csv       # only with --augment
├── augmentation_preview.png  # only for augmented image data
├── scratch/               # anything else the agent left behind
├── croissant.json
├── provenance.json
├── data/                  # AI-ready package: only the new files, no raw data
│   ├── processor.py       # copy of the generated processor
│   ├── augment.py         # with augmentation: copy of augment.py
│   ├── ade_augment/       # with augmentation: vendored library
│   └── dcat-ap-metadata.jsonld  # draft: original metadata + processor entry
├── agent.log              # live agent log, written during the run
└── agent_transcript.md    # full session transcript, written at the end
```

`provenance.json` records the harness, provider, model, run IDs, and artifact
hashes, and the result and runtime of the processor check. Under
`source_data` it records where the raw data came from: the catalog record
(`record_url`), its folder under `data/` (`path`, relative to the workspace; the
raw files are not copied into the run), a hash for every file, and, from dcat-ap-hub's `dcat-ap-sources.json`, the URL each
file was downloaded from (`origins`). Files the hub did not download, such as
ones placed by hand in a configured example folder, are listed as `unrecorded`;
downloads that failed or returned an HTML page as `failed_sources`. Files from
failed runs remain available for diagnosis.

`processor.py` defines a module-level `process(data_dir, output_dir)` function,
and `data/dcat-ap-metadata.jsonld` is the draft record of the AI-ready dataset,
built with dcat-ap-hub: the raw record's distributions, its own id `#dataset`,
`prov:wasDerivedFrom` the raw dataset, the title suffix " (AI-ready)", and an
`rdfs:Resource` for `processor.py` with `dct:conformsTo`
`https://data.hammerhai.eu/vocab/Processor`, linked via `dct:relation`. The
package does not contain the raw files: the record keeps the raw
distributions, so a consumer downloads them through dcat-ap-hub. To process a
run locally, put the package files next to the raw files:

```bash
cp -r data/<example>/<title> /tmp/ds && cp -r output/<example>/runs/<run>/data/. /tmp/ds/
```

```python
from dcat_ap_hub import Dataset

ds = Dataset.from_directory("/tmp/ds")
ds.process()  # writes /tmp/ds/processed/train.csv and test.csv
```

This runs generated code on your machine, so only process runs you trust; the
pipeline's own check runs it in the isolated container instead. The record
names the processor by the relative URL `processor.py`, so publishing the record
next to `processor.py` keeps it valid: dcat-ap-hub resolves the URL against the
record's own URL.

## MCP validation server

The dataset validators run in a separate, long-lived MCP server (`mcp_server/`).
Both harnesses call them while they work: OpenCode as `ade-tools_<tool>`, Pi
through its `ade-tools` extension under the plain tool names
(`check_split_manifests`, `validate_tabular`, `validate_image`,
`validate_audio`, `validate_augmentation`).

The host uses the same server after the agent reports completion. The agent
declares the calls it ran in `validation.json` (modality plus tool and
arguments). The host replays them, adds `check_split_manifests`, the
`augment.py` check and the isolated `process()`/`augment()` re-run, and sends any
failures back into the same agent session. This repeats up to
`--feedback-rounds` times (default 2); after that the run fails with the
remaining problems. Every round is recorded under
`source_data.host_validation` in `provenance.json`.

- Start it once with `./scripts/mcp start`; it keeps running and restarts with
  Docker (`./scripts/mcp stop` stops it, `./scripts/mcp status` shows it).
- Run `./scripts/mcp start` again after changing `mcp_server/`, to rebuild it.
- The CLI refuses to start when the server is unreachable
  (`--mcp-url`, default `http://127.0.0.1:8765/mcp`). `--no-host-validation`
  skips only the replay of the agent's tool calls, for debugging.

Details: [mcp_server/README.md](mcp_server/README.md).
