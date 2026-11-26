# Migration plan: Pi and OpenCode to current versions

Research as of 2026-11-25. None of this is implemented yet. Several points were
checked in advance (without changing the project, in a scratch directory): see
"Checked in advance".

> **Update 2026-11-26 (consolidation branch):** Pi on 0.82.1 now reaches the MCP
> validation tools through our own extension `docker/pi/extensions/ade-tools.ts`
> (0.82.1 has no MCP support). Phase 2 below can replace that extension with
> Pi's built-in MCP (`-e builtin:mcp`) once Pi is upgraded. Pi tool names would
> then change to `mcp__ade_tools__<tool>`: update `docker/pi/runner.py`
> (`--tools`), the skills and `system.md`. The host's `validation.json` replay
> uses plain tool names and is unaffected.

## Summary

| Harness | In the project | Current | Jump | Recommendation |
|---|---|---|---|---|
| Pi (`@earendil-works/pi-coding-agent`) | 0.82.1 (2026-07-25) | **1.6.1** (2026-11-25) | 29 releases, 0.x → 1.x | **Migrate next** (phase 1), then optionally built-in MCP (phase 2) |
| OpenCode 1.x (`opencode-ai`) | 1.18.9 (2026-07-28) | **1.19.6** (2026-11-17) | minor | **Migrate next** (phase 3), low risk |
| OpenCode 2.x (`@opencode/cli`) | – | **2.4.1** (2026-11-23) | new main product | **Not yet**; separate test branch (phase 4) |

Order: phase 0 → 1 → 3 → (2) → (4). Test and commit each phase separately, so
a rollback stays limited to one phase.

## Checked in advance (2026-11-25)

| Check | Result |
|---|---|
| Pi 1.6.1: skill list with our own `--system-prompt` | **Yes**, in the code (`dist/core/system-prompt.js`) still appended as soon as `read` or `bash` is allowed. Format unchanged (`<available_skills>`, `<name>`, `<description>`, `<location>`), but now inside a `<skills>…</skills>` section, **followed by a `<cwd>` section**. |
| Pi 1.6.1: `docker/pi/models.json` against the official schema `https://pi.dev/schemas/models.schema.json` | **Valid**, 0 errors. |
| Pi 1.6.1: runner options | All present in `docs/cli.md`; `--list-models` exists for a model check. |
| Pi 1.6.1: MCP tools and `--tools` | According to `docs/cli.md`: an MCP tool not named or matched by `--tools` is **never offered directly**, not even with `exposure: "direct"`. So phase 2 requires `mcp__ade_tools__*` in `--tools`. |
| OpenCode 1.19.6: `docker/opencode/opencode.json` | **Accepted** (`opencode debug config`), including `"share": "disabled"`, `skills.paths` and the MCP entry `ade-tools`. |
| OpenCode 1.19.6: server and Python SDK `opencode-ai` 0.1.0a36 | `/global/health` responds (`version: 1.19.6`); `session.create()` and `session.messages()` work; `session.chat()` has the same parameters (`mode`, `system`, `provider_id`, `model_id`). **Not tested:** a real chat call and the event stream (`event.list()`); both need a run. |

## Current state in the project (what the harnesses use)

**Pi**
- Version: `docker/pi/Dockerfile` (`ARG PI_VERSION=0.82.1`) and `compose.pi.yml`
  (`PI_VERSION: "${PI_VERSION:-0.82.1}"`). Base image `node:24-trixie-slim`.
- Invocation in `docker/pi/runner.py`: `--mode json`, `--provider`, `--model`,
  `--session-dir`, `--no-context-files`, `--no-extensions`, `-e
  /etc/pi/extensions/ade-tools.ts`, `--no-skills`, `--skill /etc/pi/skills`,
  `--no-prompt-templates`, `--no-themes`, `--no-approve`,
  `--tools read,bash,edit,write,grep,find,ls,<ade tools>`, `--system-prompt`,
  `--continue`.
- `docker/pi/entrypoint.sh` copies `/etc/pi/models.json` to `$PI_CODING_AGENT_DIR`.
- Environment: `PI_CODING_AGENT_DIR=/tmp/pi-home/agent`, `PI_OFFLINE=1`, `PI_TELEMETRY=0`.
- `src/agentic_data_engineer/agent/pi.py` reads JSON events: `message_start`,
  `message_update` (only `assistantMessageEvent` deltas), `tool_execution_start/end`,
  `agent_end`, `session`.

**OpenCode**
- Version: `docker/opencode/Dockerfile` (`ARG OPENCODE_VERSION=1.18.9`, `npm install -g opencode-ai@…`)
  and `compose.opencode.yml`. Locally installed CLI: 1.18.2.
- Config `docker/opencode/opencode.json` in V1 format: `provider`, `enabled_providers`,
  `share`, `skills.paths`, `mcp.<name>` with `enabled`, `permission` as an object.
- The harness `src/agentic_data_engineer/agent/opencode.py` uses the **Python SDK
  `opencode-ai` 0.1.0a36** (Stainless, last upload 2025-08-27): `session.create()`,
  `session.chat(..., mode, system, extra_body)`, `session.messages()`, `event.list()`.
- The sandbox attestation compares a hash of `opencode.json`
  (`opencode_sandbox.py`); every config change restarts the container (intended).

## Pi: then (0.82.1) and now (1.6.1)

Most important changes according to the package's `CHANGELOG.md` (1.6.1):

| Version | Change | Relevance for us |
|---|---|---|
| 0.84.0 | JSON mode: `message_update` contains only deltas (no cumulative `message`/`partial`) | **No change needed**: `pi.py` reads only deltas. The `_retained_log_line` filter for partial snapshots becomes a no-op, but does no harm. |
| 0.99.0 | **MCP, code mode and tool search as built-in extensions** | Enables native MCP (phase 2). Note: according to the CLI docs `--no-extensions` also disables built-in extensions; re-enable MCP with `-e builtin:mcp`. |
| 1.0.0 | Fullscreen TUI by default; `--provider` without `--model` is now an error | Irrelevant (we use `--mode json` and always pass both). |
| 1.2.0 | Published JSON schemas; `models.json` and themes are validated at startup | Check `docker/pi/models.json` for warnings/errors on the first start. |
| 1.3.0 | `models.json`: base-URL overrides for `kimi-coding` need `/v1` | Irrelevant (only `gwdg`, `kit`, `blablador`). |
| 1.5.1 | OpenAI-compatible providers no longer send `"tools": []`; new `compat` fields (`promptCacheKeyMode`, `requiresNonNullAssistantContent`) | Positive for KIT/GWDG (the vLLM/LiteLLM error `tools must not be an empty array` goes away). |
| 1.6.1 | Setting `showCacheMissNotices` replaced by `notices.*` | Irrelevant (we set no `settings.json`). |

Still present (according to `docs/cli.md` 1.6.x): every option `runner.py` uses,
including `--skill` together with `--no-skills`, `--no-approve`, `--session-dir`,
`--continue`, `--system-prompt`; `PI_OFFLINE`/`--offline`; `PI_CODING_AGENT_DIR`.
Node requirement: `>=22.19.0`; the image uses Node 24.

Prompt note: `prompts/skill-based/system.md` says "an `<available_skills>` block
**at the end of these instructions**". In Pi 1.6.1 a `<cwd>` section follows it.
When upgrading, change the wording to "in these instructions" (one line).

## OpenCode: then (1.18.9) and now

### 1.x line (1.19.0 – 1.19.6)

| Version | Change | Relevance |
|---|---|---|
| 1.19.0 | `opencode upgrade --major` for OpenCode 2; updates no longer automatic | Irrelevant (version is pinned in the image). |
| 1.19.1 | **Session sharing discontinued** | We set `"share": "disabled"`; check that the key is still accepted (`opencode debug config`). |
| 1.19.2 | 1.x stays on 1.x; the install script does not install 2.x | Confirms: `npm install -g opencode-ai@1.19.6` stays 1.x. |
| 1.19.3 | Reasoning variants from model options | Irrelevant. |
| 1.19.4 | Bun runtime 1.4.4 (security fixes) | Positive. |
| 1.19.5 | TUI worker errors no longer hang | Irrelevant (we use `serve`). |
| 1.19.6 | Large images in sessions replaced by placeholders; "request body too large" triggers compaction | Positive. |

No 1.19.x note changes config keys, `opencode serve`, the HTTP API, MCP, skills
or permissions. The JS SDK `@opencode-ai/sdk` is also at 1.19.6.

### 2.x line (OpenCode 2)

- Separate npm package **`@opencode/cli`** 2.4.1 (binaries `opencode` and
  `opencode2`), plus `@opencode/sdk` (in-process host) and `@opencode/client`
  (generated client).
- The current online docs (opencode.ai/docs) already describe the **V2 config format**:
  - `providers` instead of `provider`, API key under `settings.apiKey`; no `enabled_providers`.
  - `permissions` as a **list** of `{action, resource, effect}`; actions `shell`
    instead of `bash`, `subagent` instead of `task`; `doom_loop` no longer exists.
  - MCP under **`mcp.servers.<name>`**, with `disabled` instead of `enabled`.
  - `skills` as a list of paths/URLs; new `policies`, `agents`.
- Official migration guide: https://opencode.ai/docs/migrate-v1/ (details in phase 4).
- **Critical:** the server API is completely new (all routes under `/api/...`)
  with no compatibility layer. The Python SDK `opencode-ai` 0.1.0a36 speaks the
  V1 paths and no longer fits; the harness must be rebuilt (phase 4).
- "Plugins made for OpenCode 1 need an update" (release note 1.19.6).

## Phase 0: preparation (about 15 min)

1. Start Docker Desktop; start the MCP server: `./scripts/mcp start`.
2. Create a branch, e.g. `harness-upgrade`.
3. Record reference runs with the **old** versions (or use existing ones):
   - Pi: `machine-predictive-maintenance-classification`, `kit.deepseek-v4-flash`.
   - OpenCode: same dataset and model, with an MCP call.
4. Note the test baseline: `uv run python -m unittest discover -s tests` and
   `uv run --project mcp_server python -m unittest discover -s mcp_server/tests`.

## Phase 1: Pi 0.82.1 → 1.6.1

1. Raise the version (two places):
   - `docker/pi/Dockerfile`: `ARG PI_VERSION=1.6.1`
   - `compose.pi.yml`: `PI_VERSION: "${PI_VERSION:-1.6.1}"`
2. Build the image in advance, so the first run does not hit the stall timeout:
   ```bash
   ADE_ROOT=$PWD EXAMPLE_KEY=bearing DATA_DIR_NAME=bearing ADE_RUN_DIR=$PWD/output ADE_UID=$(id -u) ADE_GID=$(id -g) PI_REQUEST_FILE=x docker compose -f compose.pi.yml build
   ```
3. In the image check `pi --version` and `pi --help` (all runner options present?).
4. Check models: in the container `pi --list-models kit` (the schema is already
   validated; only check that `kit.deepseek-v4-flash` appears without a warning).
5. `prompts/skill-based/system.md`: "at the end of these instructions" → "in
   these instructions" (see above). In a real run check that the skill is read:
   `grep /etc/pi/skills/ agent.log`.
6. Check that the `ade-tools` extension still loads with 1.6.1 (or move to phase 2).
7. Tests: `tests/test_pi_harness.py`, `tests/test_sandbox_config.py`.
8. Real run:
   ```bash
   uv run agentic-data-engineer --example machine-predictive-maintenance-classification --harness pi --provider kit --model kit.deepseek-v4-flash
   ```
   Check: skill read, valid splits, `agent.log` without event parsing errors,
   `agent_transcript.md` present, host validation passed.
9. Commit.

Rollback: set `PI_VERSION=0.82.1` as an environment variable or revert the commit.

## Phase 2 (optional): Pi's built-in MCP instead of our extension

Prerequisite: phase 1 works. Today the `ade-tools` extension provides the
tools; this phase only replaces it with Pi's native MCP client.

1. New file `docker/pi/mcp.json`:
   ```json
   {
     "mcpServers": {
       "ade-tools": {
         "url": "http://mcp-server:8000/mcp",
         "exposure": "direct",
         "description": "Validation tools for exported train/test splits"
       }
     }
   }
   ```
   `exposure: "direct"` is required; otherwise MCP tools are only reachable
   through code mode (default `codemode`).
2. `docker/pi/Dockerfile`: `COPY docker/pi/mcp.json /etc/pi/mcp.json`;
   `docker/pi/entrypoint.sh`: also `cp /etc/pi/mcp.json "$PI_CODING_AGENT_DIR/mcp.json"`
   (Pi reads user servers from its config directory; `PI_CODING_AGENT_DIR` overrides it).
3. `docker/pi/runner.py`:
   - replace `-e /etc/pi/extensions/ade-tools.ts` with `-e builtin:mcp`;
   - in `--tools`, replace the plain names with `mcp__ade_tools__*` (tool names:
     `mcp__<server>__<tool>`, `-` becomes `_`). According to `docs/cli.md` this
     is mandatory: without a matching `--tools` entry an MCP tool is never
     offered directly.
4. `compose.pi.yml` already joins `ade-mcp`; nothing to change.
5. Prompts: add the Pi names, e.g. "(Pi: `mcp__ade_tools__validate_tabular`)",
   in `system.md` (`check_split_manifests`) and in the tabular, image, audio
   and multimodal skills. `validation.json` keeps the plain names.
6. Adjust `tests/test_sandbox_config.py` (runner tool list, extension path).
7. Check: in the container `pi mcp list`; a real run; server log
   `docker logs ade-mcp-mcp-server-1 | grep check_split_manifests`.

## Phase 3: OpenCode 1.18.9 → 1.19.6

1. Raise the version: `docker/opencode/Dockerfile` (`ARG OPENCODE_VERSION=1.19.6`) and
   `compose.opencode.yml` (`OPENCODE_VERSION: "${OPENCODE_VERSION:-1.19.6}"`).
2. Optionally update the local CLI (for `opencode debug config` checks):
   `npm install -g opencode-ai@1.19.6`.
3. Check the config: `OPENCODE_CONFIG=docker/opencode/opencode.json opencode debug config`.
   Already tested successfully with 1.19.6 (see above); this only confirms it.
4. Start the container with a test run folder, then check:
   `curl -s http://127.0.0.1:54321/mcp` (→ `ade-tools connected`), skills in the
   `skill` tool, sandbox attestation ok.
5. SDK compatibility: `session.create()`/`messages()` were tested in advance.
   Still open: a real `session.chat(...)` with `kit.deepseek-v4-flash` and the
   event stream (`agent.log` must show tool calls).
6. Tests: `tests/test_opencode_sandbox.py`, `tests/test_architecture.py`,
   `tests/test_sandbox_config.py`.
7. Real run with OpenCode, check the MCP call in the log; commit.

## Phase 4 (separate, not now): OpenCode 2

Source: https://opencode.ai/docs/migrate-v1/ and the linked pages on
permissions, MCP servers, providers, agents, config and API (read on 2026-11-26).

**Estimate:** config is simple (1–2 h), harness/sandbox/tests more like 1–2
days, plus unknowns (system prompt per request). Only start after a stable
1.19.6 state.

### Installation
- npm package **`@opencode/cli`** instead of `opencode-ai`; the binary stays
  `opencode`. V1 and V2 do not run side by side. Docker/headless use is not
  described in the guide.
- Server password: `OPENCODE_PASSWORD` (`OPENCODE_SERVER_PASSWORD` still works);
  `OPENCODE_SERVER_USERNAME` is gone, the user is always `opencode`.

### Config (`docker/opencode/opencode.json`)
V1 configs still load ("V2 normalizes supported V1 and native V2 fields in
memory"); unsupported values only produce warnings. Still, switch cleanly:

| V1 (today) | V2 |
|---|---|
| `provider.<id>` with `npm: "@ai-sdk/openai-compatible"`, `options.baseURL`, `options.apiKey` | `providers.<id>` with `package: "aisdk:@ai-sdk/openai-compatible"`, `settings.baseURL`, `settings.apiKey`; models: `id` → `modelID` |
| `enabled_providers` | no V2 field; becomes provider policies internally (the V1 spelling stays without a warning) |
| `small_model` | `agents.title.model` |
| `skills.paths` | `skills` as a list: `["/etc/opencode/skills"]` |
| `mcp.ade-tools` with `enabled: true` | `mcp.servers.ade-tools` with `type: "remote"`, `url`, **`codemode: false`** (otherwise V2 bundles the tools as `tools.<server>.<tool>` and the `ade-tools_validate_*` names in the skills no longer match), possibly `oauth: false`; `disabled` instead of `enabled` |
| `permission` object | `permissions` list of `{action, resource, effect}`, last matching rule wins; `bash` → `shell`, `task` → `subagent`; **`doom_loop` is gone** |
| `share` | not mentioned in the guide; status unclear, check when testing |

Behaviour change: `external_directory` is allowed by default in V2 (we already
use `allow`).

### Server API and harness (main effort)
"Integrations that call the V1 server API must migrate to the V2 API." There is
no compatibility layer.

| Used today (V1) | V2 |
|---|---|
| `GET /global/health` (Compose healthcheck, sandbox) | no counterpart; `GET /api/info` |
| `POST /session` | `POST /api/session` |
| `POST /session/{id}/message` via `session.chat` (waits for the answer) | `POST /api/session/{id}/prompt`: **returns immediately** once the message is queued; wait via `POST /api/experimental/session/{id}/wait` or events |
| `GET /session/{id}/message` | `GET /api/session/{id}/message` (paging: `limit`, `order`, `cursor`) |
| `GET /event` | `GET /api/event` (documented as "volatile": missed events are lost); per session `GET /api/experimental/session/{id}/log?follow=true` |
| `GET /mcp` | `GET /api/mcp` |

Consequences for the project:
- **The Python SDK `opencode-ai` goes away.** A V2 client exists only for
  JavaScript (`@opencode/client`). Switch
  `src/agentic_data_engineer/agent/opencode.py` and `opencode_logging.py` to
  direct HTTP calls (e.g. `httpx`).
- **The flow changes:** send the prompt → wait/follow events → read messages.
  The continuation, resume (host feedback) and retry logic in the harness must
  be adapted.
- **Open:** whether `POST /api/session/{id}/prompt` accepts its own system
  prompt and model per request (today we send `system.md` with every request).
  This is in the OpenAPI document `https://opencode.ai/docs/openapi.json` (not
  read yet). If not: put the system prompt as `system` of a dedicated agent in
  the config (an agent's `system` replaces the base prompt; skills and
  references are still appended), and set the model via
  `POST /api/session/{id}/model`.
- **Adjust sandbox and tests:** healthcheck in `compose.opencode.yml`
  (`/global/health`), `docker/opencode/entrypoint.sh`/`attestation_server.py`,
  `opencode_sandbox.py`, tests `test_architecture.py`, `test_opencode_sandbox.py`,
  `test_sandbox_config.py`.

### Procedure
1. **Pre-test (1–2 h):** test image with `@opencode/cli@2.4.1`, load the
   existing config, look at warnings; read the OpenAPI document; create a
   session with `curl` and send a prompt with a custom system prompt. The
   result decides the harness approach.
2. Switch the config to V2 (table above).
3. Rebuild the harness on V2 HTTP; adjust sandbox/healthcheck; adjust tests.
4. Comparison run against the 1.19.6 reference.
5. Decide: switch, or stay on 1.19.x (1.x is still maintained).

## Nightly and development builds: do not use

- **Pi** has no nightly channel: the npm channels are only `latest` (1.6.1) and
  `legacy-node20` (0.74.2). A web search also found no official nightlies, only
  community forks with their own builds.
- **OpenCode** has no channel called "nightly", but development builds:
  - 1.x (`opencode-ai`): `dev` (`0.0.0-dev-202611170722`), `beta` (August), `next` (June);
  - 2.x (`@opencode/cli`): `dev` (`0.0.0-dev-1351`), `beta` (September).
- Assessment: **unsuitable for this project.** The versions are named
  `0.0.0-…`, have no release notes, are partly replaced daily and are not marked
  stable. The pipeline is meant to be reproducible and pins versions in the
  Dockerfile and Compose; a dev build could hardly be restored later. `beta`/`next`
  of `opencode-ai` are also older than the stable 1.19.6. At most useful for a
  targeted test of a specific fix, on a throwaway branch.

## Open points

- [x] Pi 1.6: skill list still appended with a custom `--system-prompt`? → yes (code checked)
- [x] Pi 1.6: `models.json` valid? → yes (schema checked)
- [x] Pi 1.6 (phase 2): `mcp__ade_tools__*` needed in `--tools`? → yes (per CLI docs)
- [x] OpenCode 1.19.6: `"share": "disabled"` still valid? → yes (`debug config`)
- [ ] OpenCode 1.19.6: real `session.chat()` and event stream with the Python SDK
- [ ] Pi 1.6.1: a real run reads the skill and `pi.py` processes the events without errors
- [ ] Pi 1.6.1: the `ade-tools` extension still loads (or phase 2)

## Sources

- Pi: npm `@earendil-works/pi-coding-agent` 1.6.0/1.6.1: `CHANGELOG.md`, `docs/cli.md`,
  `docs/mcp.md`, `docs/skills.md`, `docs/environment-variables.md` (read from the package)
- npm registry: `opencode-ai`, `@opencode/cli`, `@opencode/sdk`, `@opencode/client`,
  `@opencode-ai/sdk`; PyPI `opencode-ai`
- OpenCode release notes: https://github.com/anomalyco/opencode/releases/tag/v1.19.0 to
  https://github.com/anomalyco/opencode/releases/tag/v1.19.6
- OpenCode migration guide V1 → V2: https://opencode.ai/docs/migrate-v1/ and
  https://opencode.ai/docs/api/, https://opencode.ai/docs/providers/,
  https://opencode.ai/docs/agents/
- OpenCode docs (V2): https://opencode.ai/docs/config, https://opencode.ai/docs/mcp-servers,
  https://opencode.ai/docs/skills, https://opencode.ai/docs/permissions
- Pi schema for `models.json`: https://pi.dev/schemas/models.schema.json
- Pi news (releases): https://pi.dev/news
- Pi 1.6.1 source in the npm package: `dist/core/system-prompt.js`, `dist/core/skills.js`
- OpenCode 1.19.6 tested locally (`npm install opencode-ai@1.19.6` in a scratch
  directory): `opencode debug config`, `opencode serve` + Python SDK
