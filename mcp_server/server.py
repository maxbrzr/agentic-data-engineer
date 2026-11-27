"""MCP server for the agentic data engineer, served over Streamable HTTP.

Run as an ASGI app (see mcp_server/Dockerfile):

    uvicorn mcp_server.server:app --host 0.0.0.0 --port 8000

Endpoints:
    /mcp     MCP Streamable HTTP endpoint
    /health  liveness check for Docker

Configuration via environment variables:
    MCP_ALLOWED_HOSTS    comma-separated Host header allowlist (e.g. "mcp-server:*")
    MCP_ALLOWED_ORIGINS  comma-separated Origin allowlist for browser clients
    MCP_LOG_LEVEL        logging level, default INFO
"""

import logging
import os

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .tools import register_tools

LOG_LEVEL = os.environ.get("MCP_LOG_LEVEL", "INFO").upper()

# Configure logging before MCPServer is created; its own setup then keeps this.
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _csv_env(name: str, default: str) -> list[str]:
    """Read a comma-separated environment variable as a list."""
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


mcp = MCPServer("agentic-data-engineer", log_level=LOG_LEVEL)
register_tools(mcp)


@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    """Liveness endpoint for the Docker healthcheck."""
    return JSONResponse({"status": "ok"})


# Inside a container the server binds to 0.0.0.0, which disables the SDK's
# automatic localhost-only DNS-rebinding protection, so the allowlists are
# always set explicitly here.
transport_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=_csv_env("MCP_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*"),
    allowed_origins=_csv_env(
        "MCP_ALLOWED_ORIGINS", "http://127.0.0.1:*,http://localhost:*"
    ),
)

# Stateless: no server-side sessions, so a restarted container does not
# invalidate connected clients.
app = mcp.streamable_http_app(
    stateless_http=True,
    transport_security=transport_security,
)

logger.info(
    "MCP server ready (allowed hosts: %s)", ", ".join(transport_security.allowed_hosts)
)
