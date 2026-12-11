"""UI Bridge MCP Server - MCP interface for UI element inspection and interaction."""

import importlib.metadata

# The version lives only in pyproject.toml; the installed metadata carries it.
__version__ = importlib.metadata.version("ui-bridge-mcp")
