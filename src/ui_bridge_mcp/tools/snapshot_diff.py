"""The snapshot-diff family: what changed since the last snapshot.

``ui_diff`` and ``sdk_diff`` take a fresh snapshot of the runner's own UI or the
connected SDK app, diff it against the previous one held in ``runtime``, and
render the change with the agent-mode refs.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp import types

from .. import runtime
from ..capture import _native_capture_result
from ..client import UIBridgeClient
from ..diff_render import _format_diff
from ..results import ToolResult, error_result, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="ui_diff",
        description="""Show what changed since the last ui_snapshot.

Returns appeared, disappeared, and modified elements.
Must call ui_snapshot at least once before using this.
If agent_mode was used, includes refs in the output.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_diff",
        description="""Show what changed since the last sdk_snapshot.

Returns appeared, disappeared, and modified elements.
Must call sdk_snapshot at least once before using this.
If agent_mode was used, includes refs in the output.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
)


async def _ui_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.control_snapshot()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    fallback = await asyncio.to_thread(_native_capture_result, data)
    if fallback is not None:
        return fallback
    elements = data.get("elements", [])
    diff = runtime.control_diff_tracker.update_and_diff(elements)
    if diff is None:
        return tool_error(
            "No previous snapshot to diff against. Call ui_snapshot first."
        )
    return [
        types.TextContent(type="text", text=_format_diff(diff, runtime.ref_manager))
    ]


async def _sdk_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_snapshot()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    elements = data.get("elements", [])
    diff = runtime.sdk_diff_tracker.update_and_diff(elements)
    if diff is None:
        return tool_error(
            "No previous snapshot to diff against. Call sdk_snapshot first."
        )
    return [
        types.TextContent(type="text", text=_format_diff(diff, runtime.ref_manager))
    ]


FAMILY = Family(
    "snapshot_diff",
    tools=TOOLS,
    handlers={
        "ui_diff": _ui_diff,
        "sdk_diff": _sdk_diff,
    },
)
