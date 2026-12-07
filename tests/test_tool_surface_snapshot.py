"""The served tool surface, pinned byte-for-byte.

``tests/fixtures/list_tools.json`` is every tool ``tools/list`` serves, in
order, as an MCP client reads it: name, description and input schema. Any
change to a tool's name, order, schema or description fails this test with a
unified diff.

A PR that changes the tool surface ON PURPOSE regenerates the fixture with
``UPDATE_TOOL_SNAPSHOT=1 pytest tests/test_tool_surface_snapshot.py`` and
commits it, so the change is visible in review. A code move (the server.py
decomposition, plan 2026-12-07-ui-bridge-mcp-server-py-splits-into-tool-family-
modules) never regenerates it: the surface must come out identical.

Fields left at ``None`` are omitted, so a new optional field in a later ``mcp``
release does not turn this red. A new field that defaults to a non-null value
does, and regenerating the fixture for it is an intended change.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
from pathlib import Path

from mcp.shared.memory import create_connected_server_and_client_session

import ui_bridge_mcp.server as server_mod

FIXTURE = Path(__file__).parent / "fixtures" / "list_tools.json"


def served_surface() -> str:
    """``tools/list`` over an in-memory client session, serialized in order."""

    async def go() -> str:
        async with create_connected_server_and_client_session(
            server_mod.server
        ) as session:
            result = await session.list_tools()
        tools = [
            t.model_dump(mode="json", by_alias=True, exclude_none=True)
            for t in result.tools
        ]
        return json.dumps(tools, indent=1, ensure_ascii=False) + "\n"

    return asyncio.run(go())


def test_served_tool_surface_matches_the_snapshot() -> None:
    served = served_surface()
    if os.environ.get("UPDATE_TOOL_SNAPSHOT") == "1":
        FIXTURE.write_text(served, encoding="utf-8", newline="\n")
    pinned = FIXTURE.read_text(encoding="utf-8")
    if served != pinned:
        diff = "".join(
            difflib.unified_diff(
                pinned.splitlines(keepends=True),
                served.splitlines(keepends=True),
                fromfile="tests/fixtures/list_tools.json",
                tofile="served tools/list",
                n=2,
            )
        )
        raise AssertionError(
            "The served tool surface differs from the snapshot. If the change is "
            "intended, regenerate it with UPDATE_TOOL_SNAPSHOT=1.\n" + diff
        )
