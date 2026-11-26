# Migrationsplan: Pi und OpenCode auf aktuelle Versionen

Stand der Recherche: 25.11.2026. Noch nichts davon ist umgesetzt. Mehrere Punkte sind
bereits vorab geprüft (ohne Projektänderung, im Scratchpad): siehe „Vorab geprüft“.

## Kurzfassung

| Harness | Im Projekt | Aktuell | Sprung | Empfehlung |
|---|---|---|---|---|
| Pi (`@earendil-works/pi-coding-agent`) | 0.82.1 (25.07.2026) | **1.6.1** (25.11.2026) | 29 Releases, 0.x → 1.x | **Morgen migrieren** (Phase 1), danach optional MCP (Phase 2) |
| OpenCode 1.x (`opencode-ai`) | 1.18.9 (28.07.2026) | **1.19.6** (17.11.2026) | Minor | **Morgen migrieren** (Phase 3), geringes Risiko |
| OpenCode 2.x (`@opencode/cli`) | – | **2.4.1** (23.11.2026) | neues Hauptprodukt | **Nicht morgen**; eigener Test-Branch (Phase 4) |

Reihenfolge: Phase 0 → 1 → 3 → (2) → (4). Jede Phase einzeln testen und committen, damit
ein Rückschritt auf eine Phase begrenzt bleibt.

## Vorab geprüft (25.11.)

| Prüfung | Ergebnis |
|---|---|
| Pi 1.6.1: Skill-Liste bei eigenem `--system-prompt` | **Ja**, im Code (`dist/core/system-prompt.js`) weiterhin angehängt, sobald `read` oder `bash` freigegeben ist. Format unverändert (`<available_skills>`, `<name>`, `<description>`, `<location>`), aber jetzt in einem Abschnitt `<skills>…</skills>`, **gefolgt von einem Abschnitt `<cwd>`**. |
| Pi 1.6.1: `docker/pi/models.json` gegen offizielles Schema `https://pi.dev/schemas/models.schema.json` | **Gültig**, 0 Fehler. |
| Pi 1.6.1: Runner-Optionen | Alle in `docs/cli.md` vorhanden; `--list-models` existiert für einen Modell-Check. |
| Pi 1.6.1: MCP-Tools und `--tools` | Laut `docs/cli.md`: Ein MCP-Tool, das keine `--tools`-Angabe nennt oder per Muster erfasst, wird **nie direkt** angeboten, auch nicht mit `exposure: "direct"`. Für Phase 2 also zwingend `mcp__ade_tools__*` in `--tools`. |
| OpenCode 1.19.6: `docker/opencode/opencode.json` | **Akzeptiert** (`opencode debug config`), inklusive `"share": "disabled"`, `skills.paths` und dem MCP-Eintrag `ade-tools`. |
| OpenCode 1.19.6: Server und Python-SDK `opencode-ai` 0.1.0a36 | `/global/health` antwortet (`version: 1.19.6`); `session.create()` und `session.messages()` funktionieren; `session.chat()` hat dieselben Parameter (`mode`, `system`, `provider_id`, `model_id`). **Nicht getestet:** ein echter Chat-Aufruf und der Event-Stream (`event.list()`), beides braucht einen Lauf. |

## Ist-Stand im Projekt (was von den Harnesses benutzt wird)

**Pi**
- Version: `docker/pi/Dockerfile` (`ARG PI_VERSION=0.82.1`) und `compose.pi.yml`
  (`PI_VERSION: "${PI_VERSION:-0.82.1}"`). Basis-Image `node:24-trixie-slim`.
- Aufruf in `docker/pi/runner.py`: `--mode json`, `--provider`, `--model`, `--session-dir`,
  `--no-context-files`, `--no-extensions`, `--no-skills`, `--skill /etc/pi/skills`,
  `--no-prompt-templates`, `--no-themes`, `--no-approve`,
  `--tools read,bash,edit,write,grep,find,ls`, `--system-prompt`, `--continue`.
- `docker/pi/entrypoint.sh` kopiert `/etc/pi/models.json` nach `$PI_CODING_AGENT_DIR`.
- Umgebung: `PI_CODING_AGENT_DIR=/tmp/pi-home/agent`, `PI_OFFLINE=1`, `PI_TELEMETRY=0`.
- `src/agentic_data_engineer/agent/pi.py` liest JSON-Events: `message_start`,
  `message_update` (nur `assistantMessageEvent`-Deltas), `tool_execution_start/end`,
  `agent_end`, `session`.

**OpenCode**
- Version: `docker/opencode/Dockerfile` (`ARG OPENCODE_VERSION=1.18.9`, `npm install -g opencode-ai@…`)
  und `compose.opencode.yml`. Lokal installierte CLI: 1.18.2.
- Config `docker/opencode/opencode.json` im V1-Format: `provider`, `enabled_providers`,
  `share`, `skills.paths`, `mcp.<name>` mit `enabled`, `permission` als Objekt.
- Harness `src/agentic_data_engineer/agent/opencode.py` nutzt das **Python-SDK
  `opencode-ai` 0.1.0a36** (Stainless, letzter Upload 27.08.2025): `session.create()`,
  `session.chat(..., mode, system, extra_body)`, `session.messages()`, `event.list()`.
- Sandbox-Attestation vergleicht einen Hash von `opencode.json`
  (`opencode_sandbox.py`); jede Config-Änderung startet den Container neu (gewollt).

## Pi: damals (0.82.1) und heute (1.6.1)

Wichtigste Änderungen laut `CHANGELOG.md` des Pakets 1.6.1:

| Version | Änderung | Relevanz für uns |
|---|---|---|
| 0.84.0 | JSON-Modus: `message_update` enthält nur noch Deltas (kein kumulatives `message`/`partial`) | **Keine Anpassung nötig**: `pi.py` liest nur Deltas. Der Filter `_retained_log_line` für Partial-Snapshots wird wirkungslos, schadet aber nicht. |
| 0.99.0 | **MCP, Codemode und Tool-Search als eingebaute Erweiterungen** | Ermöglicht die MCP-Anbindung (Phase 2). Wichtig: `--no-extensions` schaltet laut CLI-Doku auch eingebaute Erweiterungen ab; MCP dann mit `-e builtin:mcp` wieder zuschalten. |
| 1.0.0 | Fullscreen-TUI als Standard; `--provider` ohne `--model` ist jetzt ein Fehler | Irrelevant (wir nutzen `--mode json` und geben immer beide an). |
| 1.2.0 | Veröffentlichte JSON-Schemas; `models.json` und Themes werden beim Start validiert | `docker/pi/models.json` beim ersten Start auf Warnungen/Fehler prüfen. |
| 1.3.0 | `models.json`: Base-URL-Overrides für `kimi-coding` brauchen `/v1` | Irrelevant (nur `gwdg`, `kit`). |
| 1.5.1 | OpenAI-kompatible Provider senden kein `"tools": []` mehr; neue `compat`-Felder (`promptCacheKeyMode`, `requiresNonNullAssistantContent`) | Positiv für KIT/GWDG (vLLM/LiteLLM-Fehler `tools must not be an empty array` entfällt). |
| 1.6.1 | Einstellung `showCacheMissNotices` ersetzt durch `notices.*` | Irrelevant (wir setzen keine `settings.json`). |

Unverändert vorhanden (laut `docs/cli.md` 1.6.x): alle Optionen, die `runner.py` nutzt,
inklusive `--skill` zusammen mit `--no-skills`, `--no-approve`, `--session-dir`,
`--continue`, `--system-prompt`; `PI_OFFLINE`/`--offline`; `PI_CODING_AGENT_DIR`.
Node-Anforderung: `>=22.19.0` – das Image nutzt Node 24.

Prompt-Hinweis: `prompts/skill-based/system.md` sagt „an `<available_skills>` block **at the
end of these instructions**“. In Pi 1.6.1 folgt danach noch der Abschnitt `<cwd>`. Beim
Update die Formulierung auf „in these instructions“ ändern (eine Zeile).

## OpenCode: damals (1.18.9) und heute

### 1.x-Linie (1.19.0 – 1.19.6)

| Version | Änderung | Relevanz |
|---|---|---|
| 1.19.0 | `opencode upgrade --major` für OpenCode 2; Updates nicht mehr automatisch | Irrelevant (Version ist im Image fest). |
| 1.19.1 | **Session-Sharing eingestellt** | Wir setzen `"share": "disabled"`; prüfen, ob der Key noch akzeptiert wird (`opencode debug config`). |
| 1.19.2 | 1.x bleibt auf 1.x; Install-Skript installiert kein 2.x | Bestätigt: `npm install -g opencode-ai@1.19.6` bleibt 1.x. |
| 1.19.3 | Reasoning-Varianten aus Modell-Optionen | Irrelevant. |
| 1.19.4 | Bun-Runtime 1.4.4 (Sicherheitsfixes) | Positiv. |
| 1.19.5 | TUI-Worker-Fehler hängen nicht mehr | Irrelevant (wir nutzen `serve`). |
| 1.19.6 | Großbilder in Sessions durch Platzhalter ersetzt; „request body too large“ löst Kompaktierung aus | Positiv. |

In keiner 1.19.x-Note: Änderungen an Config-Keys, `opencode serve`, HTTP-API, MCP,
Skills oder Permissions. JS-SDK `@opencode-ai/sdk` ist ebenfalls bei 1.19.6.

### 2.x-Linie (OpenCode 2)

- Eigenes npm-Paket **`@opencode/cli`** 2.4.1 (Binaries `opencode` und `opencode2`),
  dazu `@opencode/sdk` (In-Process-Host) und `@opencode/client` (generierter Client).
- Die aktuelle Online-Doku (opencode.ai/docs) beschreibt bereits das **V2-Config-Format**:
  - `providers` statt `provider`, API-Key unter `settings.apiKey`; kein `enabled_providers`.
  - `permissions` als **Liste** von `{action, resource, effect}`; Aktionen `shell` statt
    `bash`, `subagent` statt `task`; `doom_loop` gibt es nicht mehr.
  - MCP unter **`mcp.servers.<name>`**, mit `disabled` statt `enabled`.
  - `skills` als Liste von Pfaden/URLs; neu `policies`, `agents`.
- Offizieller Migrationsleitfaden: https://opencode.ai/docs/migrate-v1/ (Details in
  Phase 4).
- **Kritisch:** Die Server-API ist komplett neu (alle Routen unter `/api/...`) und hat
  keine Kompatibilitätsschicht. Das Python-SDK `opencode-ai` 0.1.0a36 spricht die
  V1-Pfade und passt damit nicht mehr; der Harness muss umgebaut werden (Phase 4).
- „Plugins made for OpenCode 1 need an update“ (Release-Note 1.19.6).

## Phase 0: Vorbereitung (ca. 15 min)

1. Docker Desktop starten; MCP-Server starten: `./scripts/mcp start`.
2. Eigenen Branch anlegen, z. B. `harness-upgrade`.
3. Referenzläufe mit den **alten** Versionen festhalten (oder vorhandene nehmen):
   - Pi: `machine-predictive-maintenance-classification`, `kit.deepseek-v4-flash`
     (vorhanden: `…__8934fa6b`).
   - OpenCode: gleicher Datensatz und Modell (vorhanden: `…__3408d283`, mit MCP-Aufruf).
4. Baseline Tests notieren: `uv run --extra opencode --with pytest python -m pytest -q`
   (zuletzt 160 bestanden, 11 bekannte Sammelfehler durch `test_*`-Funktionsnamen).

## Phase 1: Pi 0.82.1 → 1.6.1

1. Version anheben (zwei Stellen):
   - `docker/pi/Dockerfile`: `ARG PI_VERSION=1.6.1`
   - `compose.pi.yml`: `PI_VERSION: "${PI_VERSION:-1.6.1}"`
2. Image vorab bauen, damit der erste Lauf nicht in den 60-s-Stall-Timeout läuft
   (beim letzten Pi-Lauf brachen die ersten zwei Versuche deshalb ab):
   ```bash
   ADE_ROOT=$PWD EXAMPLE_KEY=bearing ADE_RUN_DIR=$PWD/output ADE_UID=$(id -u) ADE_GID=$(id -g) PI_REQUEST_FILE=x docker compose -f compose.pi.yml build
   ```
3. Im Image prüfen: `pi --version`, `pi --help` (alle Runner-Optionen vorhanden?).
4. Modelle prüfen: im Container `pi --list-models kit` (das Schema ist bereits validiert;
   hier nur prüfen, dass `kit.deepseek-v4-flash` erscheint und keine Warnung kommt).
5. `prompts/skill-based/system.md`: „at the end of these instructions“ → „in these
   instructions“ (siehe oben). Im echten Lauf dann prüfen, dass der Skill gelesen wird:
   `grep /etc/pi/skills/ pi_run_*.log`.
6. Tests: `tests/test_pi_harness.py`, `tests/test_sandbox_config.py`.
7. Echter Lauf:
   ```bash
   uv run --extra opencode agentic-data-engineer --example machine-predictive-maintenance-classification --harness pi --provider kit --model kit.deepseek-v4-flash --prompt prompts/skill-based/system.md
   ```
   Prüfen: Skill gelesen, Splits gültig, `pi_run_*.log` ohne Event-Parsing-Fehler,
   Abschlussbericht `pi_report_*.md` vorhanden.
8. Commit.

Rückweg: `PI_VERSION=0.82.1` als Umgebungsvariable setzen oder Commit zurücknehmen.

## Phase 2 (optional): Pi an den MCP-Server anbinden

Voraussetzung: Phase 1 läuft. Die Skills verlangen MCP-Tools (`validate_tabular` usw.);
ohne Anbindung meldet der Agent unter Pi die Validierung als „blocked“.

1. Neue Datei `docker/pi/mcp.json`:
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
   `exposure: "direct"` ist nötig, sonst sind MCP-Tools standardmäßig nur über Codemode
   erreichbar (Default `codemode`).
2. `docker/pi/Dockerfile`: `COPY docker/pi/mcp.json /etc/pi/mcp.json`;
   `docker/pi/entrypoint.sh`: zusätzlich `cp /etc/pi/mcp.json "$PI_CODING_AGENT_DIR/mcp.json"`
   (Pi liest User-Server aus dem Config-Verzeichnis, `PI_CODING_AGENT_DIR` überschreibt es).
3. `docker/pi/runner.py`:
   - nach `--no-extensions` zusätzlich `-e builtin:mcp`;
   - in `--tools` `mcp__ade_tools__*` ergänzen (Tool-Namen: `mcp__<server>__<tool>`,
     `-` wird zu `_`). Laut `docs/cli.md` zwingend: Ohne passende `--tools`-Angabe wird
     ein MCP-Tool nie direkt angeboten.
4. `compose.pi.yml`: Netze `default` + `ade-mcp` (wie `compose.opencode.yml`), unten
   `ade-mcp` als `external`; `scripts/pi`: Netz anlegen, falls es fehlt.
5. Prompts: In den Skills stehen nur OpenCode-Namen (`ade-tools_validate_tabular`).
   Pi-Namen ergänzen, z. B. „(Pi: `mcp__ade_tools__validate_tabular`)“, in `system.md`
   (`check_split_manifests`) und in tabular/image/audio/multimodal-Skills.
6. Tests in `tests/test_sandbox_config.py` anpassen (Runner-Tool-Liste).
7. Prüfen: im Container `pi mcp list`; echter Lauf; Server-Log
   `docker logs ade-mcp-mcp-server-1 | grep check_split_manifests`.

## Phase 3: OpenCode 1.18.9 → 1.19.6

1. Version anheben: `docker/opencode/Dockerfile` (`ARG OPENCODE_VERSION=1.19.6`) und
   `compose.opencode.yml` (`OPENCODE_VERSION: "${OPENCODE_VERSION:-1.19.6}"`).
2. Optional lokale CLI aktualisieren (für `opencode debug config`-Prüfungen):
   `npm install -g opencode-ai@1.19.6`.
3. Config prüfen: `OPENCODE_CONFIG=docker/opencode/opencode.json opencode debug config`.
   Vorab bereits mit 1.19.6 erfolgreich getestet (siehe oben); nur zur Bestätigung.
4. Container starten mit Test-Lauf-Ordner, dann prüfen:
   `curl -s http://127.0.0.1:54321/mcp` (→ `ade-tools connected`), Skills im
   `skill`-Tool, Sandbox-Attestation ok.
5. SDK-Kompatibilität: `session.create()`/`messages()` sind vorab getestet. Offen ist ein
   echter `session.chat(...)` mit `kit.deepseek-v4-flash` und der Event-Stream
   (`opencode_run_*.log` muss Tool-Aufrufe zeigen).
6. Tests: `tests/test_opencode_sandbox.py`, `tests/test_architecture.py`,
   `tests/test_sandbox_config.py`.
7. Echter Lauf mit OpenCode, MCP-Aufruf im Log prüfen; Commit.

## Phase 4 (separat, nicht morgen): OpenCode 2

Quelle: https://opencode.ai/docs/migrate-v1/ sowie die verlinkten Seiten zu Permissions,
MCP-Servern, Providern, Agents, Config und API (gelesen am 26.11.2026).

**Einschätzung:** Config einfach (1–2 h), Harness/Sandbox/Tests eher 1–2 Tage, plus
Unbekanntes (Systemprompt pro Anfrage). Erst nach stabilem 1.19.6-Stand angehen.

### Installation
- npm-Paket **`@opencode/cli`** statt `opencode-ai`; Binary bleibt `opencode`. V1 und V2
  laufen nicht nebeneinander. Docker/Headless ist im Leitfaden nicht beschrieben.
- Server-Passwort: `OPENCODE_PASSWORD` (`OPENCODE_SERVER_PASSWORD` geht weiter);
  `OPENCODE_SERVER_USERNAME` entfällt, Benutzer ist immer `opencode`.

### Config (`docker/opencode/opencode.json`)
V1-Configs werden weiter geladen („V2 normalizes supported V1 and native V2 fields in
memory“); nicht unterstützte Werte erzeugen nur Warnungen. Trotzdem sauber umstellen:

| V1 (heute) | V2 |
|---|---|
| `provider.<id>` mit `npm: "@ai-sdk/openai-compatible"`, `options.baseURL`, `options.apiKey` | `providers.<id>` mit `package: "aisdk:@ai-sdk/openai-compatible"`, `settings.baseURL`, `settings.apiKey`; Modelle: `id` → `modelID` |
| `enabled_providers` | kein V2-Feld; wird intern zu Provider-Policies (V1-Schreibweise bleibt ohne Warnung) |
| `small_model` | `agents.title.model` |
| `skills.paths` | `skills` als Liste: `["/etc/opencode/skills"]` |
| `mcp.ade-tools` mit `enabled: true` | `mcp.servers.ade-tools` mit `type: "remote"`, `url`, **`codemode: false`** (sonst bündelt V2 die Tools als `tools.<server>.<tool>` und die Namen `ade-tools_validate_*` aus den Skills stimmen nicht mehr), ggf. `oauth: false`; `disabled` statt `enabled` |
| `permission`-Objekt | `permissions`-Liste aus `{action, resource, effect}`, letzte passende Regel gewinnt; `bash` → `shell`, `task` → `subagent`; **`doom_loop` entfällt** |
| `share` | im Leitfaden nicht erwähnt – Status unklar, beim Test prüfen |

Verhaltensänderung: `external_directory` ist in V2 standardmäßig erlaubt (bei uns ohnehin
`allow`).

### Server-API und Harness (Hauptaufwand)
„Integrations that call the V1 server API must migrate to the V2 API.“ Es gibt keine
Kompatibilitätsschicht.

| Heute genutzt (V1) | V2 |
|---|---|
| `GET /global/health` (Compose-Healthcheck, Sandbox) | kein Gegenstück; `GET /api/info` |
| `POST /session` | `POST /api/session` |
| `POST /session/{id}/message` über `session.chat` (wartet bis zur Antwort) | `POST /api/session/{id}/prompt` – **kehrt sofort zurück**, wenn die Nachricht eingereiht ist; Warten über `POST /api/experimental/session/{id}/wait` oder Events |
| `GET /session/{id}/message` | `GET /api/session/{id}/message` (Paging: `limit`, `order`, `cursor`) |
| `GET /event` | `GET /api/event` (laut Doku „volatile“: verpasste Events gehen verloren); pro Session `GET /api/experimental/session/{id}/log?follow=true` |
| `GET /mcp` | `GET /api/mcp` |

Folgen für das Projekt:
- **Python-SDK `opencode-ai` entfällt.** Ein V2-Client existiert nur für JavaScript
  (`@opencode/client`). `src/agentic_data_engineer/agent/opencode.py` und
  `opencode_logging.py` auf direkte HTTP-Aufrufe (z. B. `httpx`) umstellen.
- **Ablauf ändert sich:** Prompt senden → warten/Events verfolgen → Nachrichten lesen. Die
  Fortsetzungs- und Retry-Logik im Harness muss darauf angepasst werden.
- **Offen:** ob `POST /api/session/{id}/prompt` einen eigenen Systemprompt und das
  Modell pro Anfrage annimmt (heute schicken wir `system.md` mit jeder Anfrage). Steht im
  OpenAPI-Dokument `https://opencode.ai/docs/openapi.json` (noch nicht gelesen). Falls
  nicht: Systemprompt als `system` eines eigenen Agenten in die Config (Agent-`system`
  ersetzt den Basis-Prompt; Skills und Referenzen werden weiter angehängt), Modell über
  `POST /api/session/{id}/model`.
- **Sandbox und Tests anpassen:** Healthcheck in `compose.opencode.yml`
  (`/global/health`), `docker/opencode/entrypoint.sh`/`attestation_server.py`,
  `opencode_sandbox.py`, Tests `test_architecture.py`, `test_opencode_sandbox.py`,
  `test_sandbox_config.py`.

### Vorgehen
1. **Vorab-Test (1–2 h):** Test-Image mit `@opencode/cli@2.4.1`, bestehende Config
   laden, Warnungen ansehen; OpenAPI-Dokument lesen; per `curl` Session anlegen und einen
   Prompt mit eigenem Systemprompt senden. Ergebnis entscheidet über den Harness-Ansatz.
2. Config auf V2 umstellen (Tabelle oben).
3. Harness auf V2-HTTP umbauen; Sandbox/Healthcheck anpassen; Tests anpassen.
4. Vergleichslauf gegen die 1.19.6-Referenz (Nightly-Logs mit `versions.txt`).
5. Entscheidung: umsteigen oder auf 1.19.x bleiben (1.x wird weiter gepflegt).

## Nightly- und Entwicklungs-Builds: nicht verwenden

- **Pi** hat keinen Nightly-Kanal: Die npm-Kanäle sind nur `latest` (1.6.1) und
  `legacy-node20` (0.74.2). Eine Websuche fand ebenfalls keine offiziellen Nightlies, nur
  Community-Forks mit eigenen Builds.
- **OpenCode** hat keinen Kanal namens „nightly“, aber Entwicklungs-Builds:
  - 1.x (`opencode-ai`): `dev` (`0.0.0-dev-202611170722`), `beta` (August), `next` (Juni);
  - 2.x (`@opencode/cli`): `dev` (`0.0.0-dev-1351`, heute), `beta` (September).
- Bewertung: **für dieses Projekt ungeeignet.** Die Versionen heißen `0.0.0-…`, haben keine
  Release-Notes, werden teils täglich ersetzt und sind nicht als stabil gekennzeichnet.
  Die Pipeline soll reproduzierbar laufen und pinnt Versionen in Dockerfile und Compose;
  ein Dev-Build ließe sich später kaum wiederherstellen. `beta`/`next` von `opencode-ai`
  sind zudem älter als das stabile 1.19.6. Höchstens für einen gezielten Test einer
  bestimmten Fehlerbehebung sinnvoll, dann auf einem Wegwerf-Branch.

## Offene Punkte, die morgen geklärt werden müssen

- [x] Pi 1.6: Skill-Liste bei eigenem `--system-prompt` weiterhin angehängt? → ja (Code geprüft)
- [x] Pi 1.6: `models.json` gültig? → ja (Schema geprüft)
- [x] Pi 1.6 (Phase 2): `mcp__ade_tools__*` in `--tools` nötig? → ja (laut CLI-Doku)
- [x] OpenCode 1.19.6: `"share": "disabled"` noch gültig? → ja (`debug config`)
- [ ] OpenCode 1.19.6: echter `session.chat()` und Event-Stream mit dem Python-SDK
- [ ] Pi 1.6.1: echter Lauf liest den Skill und `pi.py` verarbeitet die Events fehlerfrei

## Quellen

- Pi: npm `@earendil-works/pi-coding-agent` 1.6.0/1.6.1 – `CHANGELOG.md`, `docs/cli.md`,
  `docs/mcp.md`, `docs/skills.md`, `docs/environment-variables.md` (aus dem Paket gelesen)
- npm-Registry: `opencode-ai`, `@opencode/cli`, `@opencode/sdk`, `@opencode/client`,
  `@opencode-ai/sdk`; PyPI `opencode-ai`
- OpenCode Release-Notes: https://github.com/anomalyco/opencode/releases/tag/v1.19.0 bis
  https://github.com/anomalyco/opencode/releases/tag/v1.19.6
- OpenCode-Migrationsleitfaden V1 → V2: https://opencode.ai/docs/migrate-v1/ sowie
  https://opencode.ai/docs/api/, https://opencode.ai/docs/providers/,
  https://opencode.ai/docs/agents/
- OpenCode-Doku (V2): https://opencode.ai/docs/config, https://opencode.ai/docs/mcp-servers,
  https://opencode.ai/docs/skills, https://opencode.ai/docs/permissions
- Pi-Schema für `models.json`: https://pi.dev/schemas/models.schema.json
- Pi-News (Releases): https://pi.dev/news
- Pi 1.6.1 Quellcode im npm-Paket: `dist/core/system-prompt.js`, `dist/core/skills.js`
- OpenCode 1.19.6 lokal getestet (`npm install opencode-ai@1.19.6` im Scratchpad):
  `opencode debug config`, `opencode serve` + Python-SDK
