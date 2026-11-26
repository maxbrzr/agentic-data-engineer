# Agentic Data Engineer

Agentic Data Engineer turns raw datasets (tabular, image, audio, document and
multimodal) into reproducible, ML-ready outputs. An agent inspects the data, chooses a task and leakage-aware split,
creates a reusable parser, and exports validated train/test data. The pipeline
then generates ML Croissant metadata and provenance.

OpenCode is the default agent harness. Pi is available as an alternative. Both
run in restricted Docker containers; no agent GUI is required.

The current version supports seven configured examples. Not implemented yet:

- dataset discovery through the Piveau REST API;
- uploading or registering results with Piveau;
- data integration across datasets.

## Enabled examples

| Example key | Data / task |
| --- | --- |
| `copper-rings-insertion-attempts` | Multimodal: RGB images, robot pose and force/torque data (Zenodo) |
| `machine-predictive-maintenance-classification` | Simple CSV, machine failure classification ([HammerHAI](https://data.hammerhai.eu/de/dataset/1697740), Kaggle download) |
| `Workpieces image dataset` | Image classification, workpiece surface defects (Zenodo) |
| `critical-manufacturing` | Local CSV |
| `Vale - Semantic Terrain Segmentation` | Image segmentation |
| `printed-paper-scratches` | Printed-paper image defects |
| `bearing` | Audio anomaly detection |

Workpieces uses the existing `data/Workpieces image dataset/` directory.

## Prompts

The default prompt is `prompts/skill-based/system.md`: a shared system skeleton
from which the agent loads modality and augmentation skills itself. See
[prompts/skill-based/README.md](prompts/skill-based/README.md).

`--output-format csv|parquet` (default `csv`) selects the manifest format
(`train.csv`/`test.csv` or `train.parquet`/`test.parquet`).

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and Docker
Desktop with Compose.

Install with OpenCode support:

```bash
uv sync --extra opencode
```

Start the validation server once (see [MCP validation server](#mcp-validation-server)):

```bash
./scripts/mcp start
```

List or run an example:

```bash
uv run --extra opencode agentic-data-engineer --list-examples
uv run --extra opencode agentic-data-engineer --example machine-predictive-maintenance-classification
```

Run the Copper Rings Insertion Attempts example with the default prompt:

```bash
uv run --extra opencode agentic-data-engineer --example copper-rings-insertion-attempts
```

The dataset pairs RGB images with robot pose and force/torque measurements.
The folders identify the insertion slot and target offset. The dataset
description does not specify success/failure labels.

Run the complete printed-paper image dataset:

```bash
uv run --extra opencode agentic-data-engineer \
  --example printed-paper-scratches \
  --harness opencode \
  --provider kit \
  --model kit.deepseek-v4-flash
```

Audio datasets use the same pipeline:

```bash
uv run --extra opencode agentic-data-engineer \
  --example bearing \
  --harness opencode \
  --provider kit \
  --model kit.deepseek-v4-flash
```

OpenCode is selected automatically and uses
`opencode/mimo-v2.6-flash-free` by default. The CLI builds the container,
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
uv run --extra opencode agentic-data-engineer \
  --example machine-predictive-maintenance-classification \
  --provider gwdg \
  --model glm-4.7
```

Complete model lists are in `docker/opencode/opencode.json` and
`docker/pi/models.json`.

You can also export `AGENT_MODEL_PROVIDER` and `AGENT_MODEL_ID` in your shell.
The API key remains in the ignored `.env` file and is injected into the
container at runtime.

## Use the KIT KI-Toolbox

KIT students can use the KI-Toolbox after completing the required ILIAS course
and signing in once at <https://ki-toolbox.scc.kit.edu>. Generate a personal
API key under `Settings > Accounts > API Key`, then add it to the ignored
`.env` file:

```dotenv
KIT_AI_API_KEY=your-current-api-key
```

The `kit` provider intentionally exposes only the local KIT-hosted models that
the SCC currently lists without per-token charges:

- `kit.gpt-oss-120b`
- `kit.mistral-small-4-119b-a8b`
- `kit.gemma4-31b-it`
- `kit.qwen3.5-397b-A17b` (no longer served by KIT; requests fail with
  "Model not found")
- `kit.minimax-m2.7-229b`
- `kit.deepseek-v4-flash`

Run one of them with either harness:

```bash
uv run --extra opencode agentic-data-engineer \
  --example machine-predictive-maintenance-classification \
  --provider kit \
  --model kit.mistral-small-4-119b-a8b

uv run agentic-data-engineer \
  --harness pi \
  --example machine-predictive-maintenance-classification \
  --provider kit \
  --model kit.mistral-small-4-119b-a8b
```

The SCC retires models over time. Check the current model table if a configured
ID stops working.

## Optional Pi harness

Pi is installed inside its Docker image, so it needs no host installation or
daemon:

```bash
uv sync

uv run agentic-data-engineer \
  --harness pi \
  --example machine-predictive-maintenance-classification \
  --provider gwdg \
  --model glm-4.7
```

Pi starts a disposable container for each turn and stores its session in the
run directory. Pi is not connected to the MCP validation server yet, so its
agents cannot call the validation tools.

## Optional data augmentation

> Do not use `--data-augmentation` for document (PDF/plain-text) or multimodal
> datasets: there is no augmentation skill for them yet, so the agent exports
> originals only and the host rejects the run because `augmentation.csv` is
> missing.

Augmentation is disabled by default. The augmentation subprompt is the file
`augmentation.md` next to the main prompt:

```text
prompts/skill-based/system.md
prompts/skill-based/augmentation.md
```

Write the augmentation instructions in `augmentation.md`, then add
`--data-augmentation` to the CLI command. The loader inserts the subprompt at the
`{{DATA_AUGMENTATION}}` placeholder of the system prompt; the agent then loads the
augmentation skill of the selected modality. A missing or empty subprompt fails
before sandbox startup or retrieval. Without the flag (or with
`--no-data-augmentation`), an explicit no-augmentation instruction is inserted
and the subprompt is not read. These flags take no `true`/`false` argument.

Only training data may be augmented after original split membership is fixed.
Source files and evaluation data remain unchanged. The agent must track source
lineage, use a recorded seed and report techniques, parameters, counts and
validation results. This feature supplies instructions; it does not itself
implement augmentation algorithms. The MCP tool `validate_augmentation` checks
lineage and targets (and pixels for images); the host does not enforce it.

Add `--test` to print the fully composed system prompt, including the active
augmentation policy and subprompt, before the run. The pipeline still executes
normally; this flag is not a dry run and does not run the software tests.

## Pipeline

```text
configured example
    → dcat-ap-hub retrieval
    → DCAT metadata preflight
    → OpenCode or Pi agent
    → parser.py + train/test manifests (CSV or Parquet) + report.md
      (agent validates via MCP tools)
    → Croissant Baker
    → croissant.json + provenance.json
```

The agent infers the task, target, preprocessing, and split from sampled data,
then writes and validates the artifacts. Retrieval, orchestration, Croissant
generation, and provenance run on the host; the agent harness and the MCP
validation server run in Docker. A common interface keeps the pipeline independent of harness and model.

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

OpenCode runs as a local service that the CLI restarts for every run with that
run's directory mounted (`./scripts/opencode start <example> <run-dir>`); Pi runs
as a disposable one-shot container per turn.

## Outputs

Each run has a unique provider/model-qualified directory, so runs never
overwrite one another:

```text
output/<example>/runs/<timestamp>__<provider>__<model>__<run-id>/
├── parser.py
├── train.csv / train.parquet
├── test.csv / test.parquet
├── <split>/...                      # copied images, audio or documents, if any
├── report.md                        # written by the agent
├── augmentation.csv                 # only with --data-augmentation
├── augmentation_preview.png         # only for augmented image data
├── croissant.json
├── provenance.json
├── <harness>_run_<session-id>.log
└── <harness>_report_<session-id>.md
```

`provenance.json` records the harness, provider, model, run IDs, and artifact
hashes. Files from failed runs remain available for diagnosis.

## MCP validation server

The dataset validators run in a separate, long-lived MCP server (`mcp_server/`).
OpenCode agents call them as tools (`ade-tools_<tool>`), for example
`check_split_manifests`, `validate_tabular` and `validate_augmentation`.

- Start it once with `./scripts/mcp start`; it keeps running and restarts with
  Docker (`./scripts/mcp stop` stops it, `./scripts/mcp status` shows it).
- Run `./scripts/mcp start` again after changing `mcp_server/`, to rebuild it.
- If it is not running, OpenCode still starts, but the validation tools are
  missing.

Details: [mcp_server/README.md](mcp_server/README.md).
