"""What a tool family declares: its tools, and the handler answering each.

Kept apart from ``registry`` so a family module can import it without importing
the registry that imports every family.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..results import ToolResult

# A handler answers one tool call. ``name`` is passed because one function often
# answers several tools (a ``ui_*``/``sdk_*`` twin, or a table-driven family).
Handler = Callable[[UIBridgeClient, str, dict[str, Any]], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Family:
    """One tool family: the tools it lists and the handler for each."""

    name: str
    tools: tuple[types.Tool, ...]
    handlers: Mapping[str, Handler]
