# MCP server

Long-lived MCP server for the agentic data engineer. It runs in its own Docker
container and Compose project (`ade-mcp`), independent of the OpenCode/Pi agent
containers: stopping or restarting an agent never stops this server.

Status: skeleton. No tools are registered yet, and no agent harness connects to it
yet.

## Layout

| File | Purpose |
| --- | --- |
| `server.py` | `MCPServer` instance, `/health` route, ASGI `app` (Streamable HTTP) |
| `tools.py` | `register_tools(mcp)`: add tools here with `@mcp.tool()` |
| `pyproject.toml`, `uv.lock` | Own small uv project; dependencies of the server only |
| `Dockerfile` | Python 3.12 slim image, dependencies via `uv` from `mcp_server/uv.lock`, non-root |
| `../compose.mcp.yml` | Service `mcp-server`, `restart: unless-stopped`, healthcheck, network `ade-mcp` |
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
(`unless-stopped`) until `./scripts/mcp stop`.

| From | URL |
| --- | --- |
| Host (testing) | `http://127.0.0.1:8765/mcp`, health: `http://127.0.0.1:8765/health` |
| Containers in network `ade-mcp` | `http://mcp-server:8000/mcp` |

## Test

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
