# Agentic Data Engineer

Turns a raw DCAT-AP dataset (tabular, image, audio, document or multimodal) into
a reproducible, ML-ready package. An agent inspects the data, picks the task and
a leakage-safe split, and writes `processor.py`. The host checks that work and
adds Croissant metadata and provenance. The agent runs in a Docker sandbox,
with OpenCode (default) or Pi as the harness.

> **Consolidation branch:** merges `main` and `Multimodal`. Open decisions are in
> [docs/consolidation-main-multimodal.md](docs/consolidation-main-multimodal.md).

## Setup

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Docker Desktop.

```bash
uv sync
cp .env.example .env   # then add at least one API key (see Providers)
```

## Run

```bash
uv run ade --list                         # examples
uv run ade machine-failure                # one example (OpenCode, KIT DeepSeek)
uv run ade bearing --harness pi --augment # Pi, with augmented training data
uv run ade https://catalog.example.org/dataset/x   # any DCAT-AP dataset URL
uv run ade --all                          # every example
```

The CLI downloads the dataset, starts the containers it needs and removes them
again when the run ends. That covers the agent container, the isolated
processor check and, if it wasn't running yet, the MCP validation server.

| Option | Meaning |
| --- | --- |
| `--harness opencode\|pi` | Agent harness (default `opencode`) |
| `--provider`, `--model` | Model; `uv run ade --list-models` lists them (default `kit/kit.deepseek-v4-flash`) |
| `--augment` | Agent adds augmented training data via `augment.py` |
| `--output-format csv\|parquet` | Manifest format (default `csv`; dcat-ap-hub reads only CSV for now) |
| `--feedback-rounds N` | How often failed host checks go back to the agent (default 2) |
| `--force-download`, `--test` | Re-download; print the composed system prompt |

`uv run ade --help` lists the advanced options (timeouts, retries, URLs).

### Examples

The 13 tabular examples come from the local catalog server of
`harvesting-scripts`. Start it first, there: `uv run harvest serve --port 8000`
(`ADE_CATALOG_URL` points elsewhere). The six non-tabular examples ship their
DCAT-AP record in the package and need no server: `copper-rings-insertion-attempts`
(multimodal), `workpieces-image-dataset`, `vale-semantic-terrain-segmentation`,
`printed-paper-scratches` (images), `bearing` (audio) and
`machine-predictive-maintenance-classification` (CSV). Downloads land in
`data/<key>/` and are reused.

## Providers

Put the key of the provider you use in `.env`; it only reaches the container
at runtime.

| Provider | `.env` key | Notes |
| --- | --- | --- |
| `kit` (default) | `KIT_TOOLBOX_API_KEY` | KIT KI-Toolbox (Settings → Accounts → API Key, after the ILIAS course). Free local models; see the [SCC model table](https://www.scc.kit.edu/dienste/ki-toolbox.php#KI-Modelle). `kit.glm-5.3-flash` often exceeds the 5-min request timeout. |
| `gwdg` | `SAIA_API_KEY` | GWDG SAIA |
| `blablador` | `BLABLADOR_API_KEY` | Helmholtz Blablador; token with `read_user` scope from [Helmholtz Codebase](https://codebase.helmholtz.cloud/-/user_settings/personal_access_tokens). Stable aliases `alias-code` (default), `alias-fast`, `alias-large`, `alias-huge`; rate-limited per alias. |
| `opencode` | – | Free OpenCode Zen models, OpenCode harness only (default `mimo-v2.6-flash-free`) |

Each provider is one file in `src/agentic_data_engineer/providers/`. After
changing one, run `scripts/sync-models` to regenerate the Docker model configs
(`--check-live` compares with the providers' live model lists). The tests fail
if the configs drift.

## How a run works

```text
dataset → dcat-ap-hub download → metadata preflight
  → agent in Docker sandbox: processor.py, train/test, report.md (+ augment.py)
  → host checks (failures go back into the same agent session)
  → isolated re-run of process()/augment() → package → croissant.json, DCAT-AP record, provenance.jsonld
```

- **Sandbox:**
  - the agent sees the dataset read-only and only the current run folder writable,
    both under neutral `/workspace/...` paths (no host paths in prompts or logs);
  - it runs as a non-root user with no capabilities and no Docker socket;
  - network access is only for the model provider and the MCP server.
- **Containers:**
  - Pi runs one `--rm` container per turn;
  - OpenCode runs a server container that starts with the run and is removed when the run ends;
  - generated code never runs on the host.
- **Validation tools:** the agent calls the MCP server's tools while it works
  (`check_split_manifests`, `validate_tabular|image|audio|series`,
  `validate_augmentation`). OpenCode sees them as `ade-tools_<tool>`, Pi as
  `mcp__ade_tools__<tool>`.
- **Host checks:** after the agent reports completion, the host:
  1. replays the agent's last call of each validator, read from the session;
     the manifest's file columns decide which validators are required;
  2. adds `check_split_manifests`;
  3. checks `report.md` (required sections) and `augment.py`;
  4. re-runs `process()` (and `augment()`) in a separate container with no
     network, requiring byte-identical manifests and files below `train/` and
     `test/`.

  Failures go back to the agent. If they remain after `--feedback-rounds`, the
  run fails.
- **Prompts:** `prompts/skill-based/system.md` plus one modality skill the
  agent loads itself ([prompts/skill-based/README.md](prompts/skill-based/README.md)).

## Augmentation

With `--augment` the agent writes `augment.py`, using only the bundled
`ade_augment` library:

```python
from ade_augment import Augmenter, image

SEED = 42

def augment(split_dir):
    aug = Augmenter(split_dir, seed=SEED, target="label")
    aug.apply(image.horizontal_flip)
    aug.apply(image.brightness, copies=2, where={"label": "scratch"}, factor=[0.8, 1.2])
    aug.write()
```

The library seeds and names every variant and writes `train_augmented.<fmt>`
(original rows first), `augmentation.csv` (lineage, parameters, hashes) and
`train/augmented/`. `train.<fmt>` stays the canonical split.

Methods:
- **image:** flips, brightness, contrast, rotation, noise, blur;
- **audio:** noise, gain, time shift, pitch shift, time stretch, reverb, Mixup;
- **spectrograms:** masks, time warp, Mixup;
- **tabular:** noise, SMOTE, Borderline-SMOTE, ADASYN, SMOTENC, SMOTEN, oversampling, smoothed bootstrap, temporal interpolation.

## Outputs

```text
output/<example>/runs/<time>__<provider>__<model>__<id>/
├── processor.py            # process(data_dir, output_dir): parse, split, export
├── train.csv  test.csv     # or .parquet; assets in train/ and test/
├── report.md               # the agent's decisions
├── augment.py  train_augmented.csv  augmentation.csv   # only with --augment
├── dcat-ap-metadata.jsonld # DCAT-AP record of the AI-ready dataset (for the catalog)
├── croissant.json          # Croissant 1.1: manifests, record sets, asset FileSets
├── provenance.jsonld       # PROV-O: activity, agents, every run and raw file with its hash
├── ade_augment/            # vendored augmentation library, only with --augment
├── scratch/                # anything else the agent left behind
└── agent.log  agent_transcript.md
```

**Metadata for the catalog.** `dcat-ap-metadata.jsonld` is a DCAT-AP
record of the AI-ready dataset: its own title and description, the raw
record's license, keywords, themes and creators, `prov:wasDerivedFrom` and
`dct:source` the raw dataset (by URI; the raw files stay its distributions),
a short `prov:wasGeneratedBy` activity (times, harness, model, checks), the
processor as an `rdfs:Resource` with the hub's profile, and `croissant.json`
and `provenance.jsonld` as distributions. The full account of the run is
`provenance.jsonld`: one graph with the activity (options, every host-check
round, the processor check), the agents and one entity per run file and per
raw file, each with its SHA-256 and origin.

Files will be hosted on S3, so every hosting-dependent URL in the three files
is a placeholder (`https://ade.invalid/run/…`, `https://ade.invalid/dataset`)
that the upload step replaces ([docs/publish-to-s3.md](docs/publish-to-s3.md),
not implemented yet). [docs/dcat-ap-hub-interface.md](docs/dcat-ap-hub-interface.md)
tracks what dcat-ap-hub still needs, e.g. following `prov:wasDerivedFrom` to
download the raw data.

## Development

```bash
uv run python -m unittest discover -s tests                          # unit tests
ADE_DOCKER_TESTS=1 uv run python -m unittest tests.test_processor_check   # + Docker checks
uv run --project mcp_server python -m unittest discover -s mcp_server/tests
./scripts/mcp start|stop|status      # MCP validation server by hand
./scripts/opencode probe <key>       # sandbox diagnostics
```

Further docs:
- [MCP server](mcp_server/README.md)
- [dcat-ap-hub interface](docs/dcat-ap-hub-interface.md)
- [OpenCode 2 (open feature)](docs/opencode-v2.md)
- [Publishing to S3 (open feature)](docs/publish-to-s3.md)
- [consolidation notes](docs/consolidation-main-multimodal.md)
