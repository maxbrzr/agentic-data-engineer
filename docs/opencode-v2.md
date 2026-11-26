# OpenCode 2 (open feature)

Status: **not started**. The project runs OpenCode **1.19.6** (and Pi 1.6.1).
OpenCode 1.x is still maintained, and nothing we need is missing from it. This
note keeps what is known about moving to OpenCode 2, for when it becomes
worthwhile, e.g. when 1.x stops getting updates.

Research as of 2026-11-26; OpenCode 2 is at 2.4.2 on npm (`@opencode/cli`).

## What changes

- Separate npm package **`@opencode/cli`** (2.4.2) (binaries `opencode` and
  `opencode2`), plus `@opencode/sdk` (in-process host) and `@opencode/client`
  (generated client).
- The current online docs (opencode.ai/docs) already describe the **V2 config format**:
  - `providers` instead of `provider`, API key under `settings.apiKey`; no `enabled_providers`.
  - `permissions` as a **list** of `{action, resource, effect}`; actions `shell`
    instead of `bash`, `subagent` instead of `task`; `doom_loop` no longer exists.
  - MCP under **`mcp.servers.<name>`**, with `disabled` instead of `enabled`.
  - `skills` as a list of paths/URLs; new `policies`, `agents`.
- Official migration guide: https://opencode.ai/docs/migrate-v1/ (details below).
- **Critical:** the server API is completely new (all routes under `/api/...`)
  with no compatibility layer. The Python SDK `opencode-ai` 0.1.0a36 speaks the
  V1 paths and no longer fits; the harness must be rebuilt (see below).
- "Plugins made for OpenCode 1 need an update" (release note 1.19.6).

Source: https://opencode.ai/docs/migrate-v1/ and the linked pages on
permissions, MCP servers, providers, agents, config and API (read on 2026-11-26).

**Estimate:** config is simple (1–2 h), harness/sandbox/tests more like 1–2
days, plus unknowns (system prompt per request). Only start after a stable
1.19.6 state.

## Installation
- npm package **`@opencode/cli`** instead of `opencode-ai`; the binary stays
  `opencode`. V1 and V2 do not run side by side. Docker/headless use is not
  described in the guide.
- Server password: `OPENCODE_PASSWORD` (`OPENCODE_SERVER_PASSWORD` still works);
  `OPENCODE_SERVER_USERNAME` is gone, the user is always `opencode`.

## Config (`docker/opencode/opencode.json`)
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

## Server API and harness (main effort)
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

## Procedure
1. **Pre-test (1–2 h):** test image with the current `@opencode/cli` (2.4.2 as of writing), load the
   existing config, look at warnings; read the OpenAPI document; create a
   session with `curl` and send a prompt with a custom system prompt. The
   result decides the harness approach.
2. Switch the config to V2 (table above).
3. Rebuild the harness on V2 HTTP; adjust sandbox/healthcheck; adjust tests.
4. Comparison run against the 1.19.6 reference.
5. Decide: switch, or stay on 1.19.x (1.x is still maintained).

## What else in this project depends on OpenCode 1.x

- Host feedback: `OpencodeHarness.resume()` sends a second prompt into the same
  session and waits for the answer. With V2 (prompt returns immediately) it
  must wait for the session to become idle.
- Container lifecycle: `OpencodeHarness.close()` stops the container via
  `scripts/opencode stop`; the V2 server must be started and stopped the same way.
- Tool names: the skills and `system.md` name the OpenCode tools
  `ade-tools_<tool>`; with V2 keep `codemode: false` so the names stay.
- Live check used for 1.19.6 (adapt for V2): run a session that calls
  `ade-tools_check_split_manifests`, then `resume()` with a feedback message and
  check that the agent acts on it.

## Do not use nightly or dev builds

OpenCode publishes `dev`/`beta` builds (`0.0.0-dev-…`) without release notes,
replaced often and not marked stable. The pipeline pins versions for
reproducibility, so test only released versions, on a separate branch.
