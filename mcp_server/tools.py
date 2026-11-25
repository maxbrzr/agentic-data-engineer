"""Tool registration for the MCP server.

Tools (e.g. split validation, augmentation) are added here later via
``@mcp.tool()`` inside ``register_tools``.
"""

from mcp.server import MCPServer


def register_tools(mcp: MCPServer) -> None:
    """Register all tools on the server. No tools are defined yet."""
