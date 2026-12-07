"""The registry composes tool families into the served surface, or refuses to."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest
from mcp import types

import ui_bridge_mcp.server as server_mod
from ui_bridge_mcp.client import UIBridgeClient
from ui_bridge_mcp.results import ToolResult, text
from ui_bridge_mcp.tools import registry
from ui_bridge_mcp.tools.family import Family


def _tool(name: str) -> types.Tool:
    return types.Tool(name=name, description=name, inputSchema={"type": "object"})


async def _answer(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    return text(name)


def test_compose_refuses_a_duplicate_an_orphan_tool_and_an_orphan_handler() -> None:
    a = Family("a", (_tool("t"),), {"t": _answer})
    with pytest.raises(ValueError, match="'t' is declared twice"):
        registry.compose([a, Family("b", (_tool("t"),), {"t": _answer})])
    with pytest.raises(ValueError, match="'u' has no handler"):
        registry.compose([Family("c", (_tool("u"),), {})])
    with pytest.raises(ValueError, match="handler 'v' answers no listed tool"):
        registry.compose([Family("d", (), {"v": _answer})])
    tools, dispatch = registry.compose([a])
    assert [t.name for t in tools] == ["t"] and set(dispatch) == {"t"}


def test_every_registered_tool_is_dispatched_and_every_dispatch_listed() -> None:
    assert registry.TOOLS, "the registry composed nothing"
    assert set(registry.DISPATCH) == {t.name for t in registry.TOOLS}


def test_no_served_tool_name_appears_twice() -> None:
    counts = Counter(t.name for t in server_mod.TOOLS)
    assert [name for name, n in counts.items() if n > 1] == []


def test_the_registry_serves_the_tail_of_the_tool_list() -> None:
    """Families leave server.py from the end, so the registry's tools are the tail."""
    tail = server_mod.TOOLS[len(server_mod.TOOLS) - len(registry.TOOLS) :]
    assert [t.name for t in tail] == [t.name for t in registry.TOOLS]
