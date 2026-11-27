# MCP server

Long-lived MCP server for the agentic data engineer. It runs in its own Docker
container and Compose project (`ade-mcp`), independent of the OpenCode/Pi agent
containers: stopping or restarting an agent never stops this server.

Status: OpenCode (`ade-tools_<tool>`) and Pi 1.6.1 (`mcp__ade_tools__<tool>`,
configured in `docker/pi/mcp.json`) both connect natively. After the
agent finishes, the host replays the calls declared in `validation.json`
against this server (`agentic_data_engineer.host_checks`) and hands failures
back to the agent.

## Tools

| Tool | Input | Purpose |
| --- | --- | --- |
| `check_split_manifests` | `run_dir` (run output directory) | train/test exist in one format (CSV or Parquet), are non-empty, have identical columns in identical order and contain no empty cells (null, NaN, blank string). Returns `ok`, row counts, columns, empty-cell counts and `problems`. |
| `validate_tabular` | `run_dir`, `target_col`, `task_type`, optional `exclude_from_numeric`, key/group/time columns, `require_chronological`, `expected_freq`/`expected_timezone` | Tabular split suite on the exported manifests: every column numeric except `exclude_from_numeric`, and no column with empty cells or infinite values. |
| `validate_image` | `run_dir`, optional target/list columns, `file_column`, `allow_repeated_files` | Scalar-path image suite: manifests, readable files, coverage, duplicates and the augmentation preview check. |
| `validate_audio` | `run_dir`, optional target/list columns and `file_column` | Scalar-path waveform suite: manifests, signatures, WAV structure, coverage and duplicates. |
| `validate_series` | `run_dir`, `time_col`, optional `file_column` (default `series_file_name`), `exclude_from_numeric`, `min_length` | Per-observation time-series files in `<split>/series/` (multimodal): safe paths in the manifest format, one file per row, exact coverage, same columns per stream, strictly increasing time column, numeric finite channels, no empty cells, no duplicate files. Returns file counts, columns and min/median/max length. |
| `validate_augmentation` | `run_dir`, `modality` (`image`/`audio`/`tabular`), `target_columns`, optional `multi_label_columns`, `file_column` | Checks `augment()`'s output (written by `ade_augment`) against the canonical `train.<fmt>`: originals preserved, audit coverage, lineage hashes, targets and, for images, changed pixels. Returns `ok`, `checked`, `not_checked`, `problems`. |

The modality tools (tabular, image, audio, series) return `ok` and `problems`; their suites stop at the
first failure. Invalid run paths or missing/ambiguous manifests are MCP
tool errors. Cross-split content checks cannot be disabled through the image or
audio tools. Their defaults use `image_file_name` and `audio_file_name`.

These are not complete task-specific validators for all annotations. Lists of
asset paths, Mel arrays, documents and multimodal associations need the
additional checks described in the skills.

`validate_augmentation` compares `train.<fmt>` (the baseline) with
`train_augmented.<fmt>` and the `augmentation.csv` schema of `ade_augment`
(see `docs/dcat-ap-hub-interface.md`). Only row hashes of Parquet manifests are
not re-checked (listed under `not_checked`).
Parser/interface and determinism checks remain in
`agentic_data_engineer.parser_validation`, to run in the agent sandbox.
Croissant validation remains host-side in `agentic_data_engineer.metadata.validation`.

Every tool path is resolved and must lie below `MCP_OUTPUT_ROOT`; other paths are
rejected.

## Layout

| File | Purpose |
| --- | --- |
| `server.py` | `MCPServer` instance, `/health` route, ASGI `app` (Streamable HTTP) |
| `tools.py` | `register_tools(mcp)`: add tools here with `@mcp.tool()` |
| `validation.py` | Dataset validation functions, independent of the host package |
| `tests/test_validation.py` | Unit tests of the validation functions |
| `pyproject.toml`, `uv.lock` | Own small uv project; dependencies of the server only |
| `Dockerfile` | Python 3.12 slim image, dependencies via `uv` from `mcp_server/uv.lock`, non-root |
| `../compose.mcp.yml` | Service `mcp-server`, `restart: unless-stopped`, healthcheck, network `ade-mcp`, read-only mounts of `data/` and `output/` |
| `../scripts/mcp` | `start`, `stop`, `logs`, `status` |

SDK: official MCP Python SDK `mcp==2.3.*` (`from mcp.server import MCPServer`).
The server is a separate uv project and does not install the main
`agentic-data-engineer` package or its dependencies. After changing
`mcp_server/pyproject.toml`, run `uv lock --project mcp_server`.

## Run

```bash
./scripts/mcp start
```

`start` creates the Docker network `ade-mcp` if it is missing, builds the image and
waits until the healthcheck passes. The container restarts automatically
(`unless-stopped`) until `./scripts/mcp stop`. Nothing else starts the server:
run `start` once before agent runs, and again after changing `mcp_server/`.

| From | URL |
| --- | --- |
| Host (testing) | `http://127.0.0.1:8765/mcp`, health: `http://127.0.0.1:8765/health` |
| Containers in network `ade-mcp` | `http://mcp-server:8000/mcp` |

## Shared files and agent connection

- `data/` and `output/` are bind-mounted **read-only** at `/workspace/data` and
  `/workspace/output`, the same paths the agent containers use, so the agent can
  pass its output directory unchanged. No host path reaches the containers.
- The container runs with the host user ID (`ADE_UID`/`ADE_GID`, set by
  `scripts/mcp`), like the agent containers.
- OpenCode: `compose.opencode.yml` joins the network `ade-mcp`, and
  `docker/opencode/opencode.json` registers the server as `ade-tools`
  (`"type": "remote"`). Tools appear as `ade-tools_<tool>`. If the server is not
  running, OpenCode still starts and reports `ade-tools` as `failed`.
- `prompts/skill-based/system.md` (section *Validate*) tells the agent to call
  `check_split_manifests` when it is available.

## Test

Run the unit tests from the repository root (no server or Docker needed):

```bash
uv run --project mcp_server python -m unittest discover -s mcp_server/tests
```

Parser tests remain under `tests/test_parser_validation.py` in the main project.
Optional manual server diagnostics:

```bash
curl http://127.0.0.1:8765/health
```

```bash
npx @modelcontextprotocol/inspector --cli http://127.0.0.1:8765/mcp --transport http --method tools/list
```

## Design decisions

- **Streamable HTTP, not stdio**: the server must outlive the agent; with stdio the
  client would start it as a child process.
- **Stateless** (`stateless_http=True`): no server-side sessions, so a restarted
  container does not break connected clients.
- **Host/Origin allowlist**: inside the container the server binds to `0.0.0.0`,
  which disables the SDK's automatic localhost-only DNS-rebinding protection. The
  allowlists are therefore set explicitly via `MCP_ALLOWED_HOSTS` and
  `MCP_ALLOWED_ORIGINS` in `compose.mcp.yml`.
- **No authentication yet**: reachable only from `127.0.0.1` on the host and from
  containers in the `ade-mcp` network.
- **Logging**: standard `logging` to the container output (`./scripts/mcp logs`).
