"""MCP Server for UI Bridge - enables AI to inspect and interact with UI elements.

This server provides tools for:
- Inspecting UI element positions, bounds, and state
- Interacting with elements (click, type, focus)
- Working with both the runner's own UI (Control mode) and SDK-integrated apps (SDK mode)

Every tool is declared and answered by a family module under ``tools/``, and
``tools.registry`` composes them into the list served here and the table
``call_tool`` dispatches through. A new tool touches one family module.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from . import runtime
from .results import ToolResult, tool_error
from .tools import registry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# MCP Server instance
server = Server("ui-bridge-mcp")

TOOLS = registry.TOOLS


@server.list_tools()  # type: ignore
async def list_tools() -> list[types.Tool]:
    """List available UI Bridge tools."""
    return TOOLS


@server.call_tool()  # type: ignore
async def call_tool(name: str, arguments: dict[str, Any]) -> ToolResult:
    """Handle tool calls. A failure is returned via ``tool_error`` (isError)."""
    ui_client = runtime.get_client()

    try:
        handler = registry.DISPATCH.get(name)
        if handler is None:
            return tool_error(f"Unknown tool: {name}")
        return await handler(ui_client, name, arguments)

    except Exception as e:
        logger.exception(f"Error calling tool {name}")
        return tool_error(f"Error: {str(e)}")


async def main() -> None:
    """Run the MCP server."""
    logger.info("Starting UI Bridge MCP server")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def run() -> None:
    """Entry point for the MCP server."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
