# Agentic Data Engineer

Agentic Data Engineer turns raw tabular datasets into reproducible, ML-ready
outputs. An agent inspects the data, chooses a task and leakage-aware split,
creates a reusable parser, and exports validated train/test data. The pipeline
then generates ML Croissant metadata and provenance.

OpenCode is the default agent harness. Pi is available as an alternative. Both
run in restricted Docker containers; no agent GUI is required.

The current version supports seven configured DCAT-AP examples. Catalogue
discovery and publishing are not implemented yet:

- dataset discovery through the Piveau REST API;
- uploading or registering results with Piveau;
- data integration across datasets;
- non-tabular data.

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

Workpieces uses the existing `data/Workpieces image dataset/` directory. Run it with
`--example "Workpieces image dataset" --prompt legacy/prompts/image-data-engineer.md`.

## Prompts

- `prompts/skill-based/` (default): shared system skeleton plus modality and
  augmentation skills; see its README.
- `legacy/prompts/`: the previous monolithic prompts per modality, kept for
  reference and comparison runs via `--prompt legacy/prompts/<name>.md`. They are
  not copied into the agent images.

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and Docker
Desktop with Compose.

Install with OpenCode support:

```bash
uv sync --extra opencode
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

Run the complete printed-paper image dataset with the image prompt:

```bash
uv run --extra opencode agentic-data-engineer \
  --example printed-paper-scratches \
  --harness opencode \
  --provider kit \
  --model kit.qwen3.5-397b-A17b \
  --prompt legacy/prompts/image-data-engineer.md
```

Audio datasets use the same pipeline with an explicit audio prompt:

```bash
uv run --extra opencode agentic-data-engineer \
  --example bearing \
  --harness opencode \
  --provider kit \
  --model kit.qwen3.5-397b-A17b \
  --prompt legacy/prompts/audio-data-engineer.md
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
- `kit.qwen3.5-397b-A17b`
- `kit.minimax-m2.7-229b`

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

The SCC has announced that all listed local models except Mistral Small 4 will
be retired at the end of August 2026. Check the current model table before
selecting a model if a configured ID stops working.

## Optional Pi harness

Pi is installed inside its Docker image, so it needs no host installation or
daemon:

```bash
uv sync

uv run agentic-data-engineer \
  --harness pi \
  --example machine-predictive-maintenance-classification \
  --provider gwdg \
  --model glm-4.7 \
```

Pi starts a disposable container for each turn and stores its session in the
run directory.

## Optional data augmentation

> Do not use `--data-augmentation` for document (PDF/plain-text) datasets with
> `prompts/skill-based/`: there is no document augmentation skill yet, so the
> agent exports originals only and the host rejects the run because
> `augmentation.csv` is missing.

Augmentation is disabled by default. Each main prompt has a matching subprompt
in an `augmentation/` folder next to it, for example:

```text
prompts/skill-based/system.md
prompts/skill-based/augmentation/system.md
legacy/prompts/image-data-engineer.md
legacy/prompts/augmentation/image-data-engineer.md
```

Write the augmentation instructions in the matching subprompt, then add
`--data-augmentation` to the CLI command. The loader inserts the subprompt under
`# Data augmentation` in the system prompt. A missing or empty subprompt fails
before sandbox startup or retrieval. Without the flag (or with
`--no-data-augmentation`), an explicit no-augmentation instruction is inserted
and the subprompt is not read. These flags take no `true`/`false` argument.

Only training data may be augmented after original split membership is fixed.
Source files and evaluation data remain unchanged. The agent must track source
lineage, use a recorded seed and report techniques, parameters, counts and
validation results. This feature supplies instructions; it does not itself
implement augmentation algorithms or independently verify their execution.

Add `--test` to print the fully composed system prompt, including the active
augmentation policy and subprompt, before the run. The pipeline still executes
normally; this flag is not a dry run and does not run the software tests.

## Pipeline

```text
configured example
    → dcat-ap-hub retrieval
    → DCAT metadata preflight
    → OpenCode or Pi agent
    → parser.py + train.csv + test.csv
    → Croissant Baker
    → croissant.json + provenance.json
```

The agent infers the task, target, preprocessing, and split from sampled data,
then writes and validates the artifacts. Retrieval, orchestration, Croissant
generation, and provenance run on the host; only the agent harness runs in
Docker. A common interface keeps the pipeline independent of harness and model.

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
├── train.csv
├── test.csv
├── croissant.json
├── provenance.json
├── <harness>_run_<session-id>.log
└── <harness>_report_<session-id>.md
```

`provenance.json` records the harness, provider, model, run IDs, and artifact
hashes. Files from failed runs remain available for diagnosis.
