"""The undo family: undo/redo state and the undo and redo actions.

Each tool exists twice: ``ui_*`` drives the runner's own UI (Control mode), and
``sdk_*`` drives the connected SDK app. Both answer through the same renderers.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from mcp import types

from ..client import UIBridgeClient, UIBridgeResponse
from ..results import ToolResult, as_dict, error_result, text, tool_error
from .family import Family, Handler

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="ui_undo_state",
        description="Get undo/redo availability and state in the runner's own UI (Control mode). Shows whether undo/redo is available, what it would reverse, stack depth, and detection sources.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_undo",
        description="Execute undo in the runner's own UI (Control mode). Uses the app's undo handler if available, otherwise dispatches Ctrl+Z.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_redo",
        description="Execute redo in the runner's own UI (Control mode). Uses the app's redo handler if available, otherwise dispatches Ctrl+Shift+Z.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_undo_state",
        description="Get undo/redo availability and state from the connected SDK app. Shows whether undo/redo is available, what it would reverse, stack depth, and detection sources.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_undo",
        description="Execute undo in the connected SDK app. Uses the app's undo handler if available, otherwise dispatches Ctrl+Z.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_redo",
        description="Execute redo in the connected SDK app. Uses the app's redo handler if available, otherwise dispatches Ctrl+Shift+Z.",
        inputSchema={"type": "object", "properties": {}},
    ),
)


def _undo_redo_result(verb: str, past: str, data: Any) -> ToolResult:
    """An undo or redo outcome. ``executed: false`` means nothing was ``past``.

    Over HTTP the SDK answers ``success({executed: false})`` when there was
    nothing to undo or redo (ui-bridge ``server/handlers.ts`` executeUndo). The
    browser relay sends the same outcome as ``success: false`` (``react/
    commandHandlers.ts`` executeUndo), which reaches the tool as a failed
    request. The runner's own UI names the outcome ``success`` rather than
    ``executed`` (runner ``useDebugInspectEvents.ts``, case "undo").
    """
    result = as_dict(data)
    executed = result.get("executed")
    if not isinstance(executed, bool):
        executed = result.get("success")
    if executed is True:
        return [types.TextContent(type="text", text=f"{verb} executed.")]
    if executed is False:
        return tool_error(f"{verb} was not available: nothing was {past}.")
    return tool_error(
        f"{verb} outcome UNKNOWN: the response carried no boolean 'executed' "
        f"(got {executed!r}). Whether anything was {past} is not known."
    )


def _undo_state_result(data: Any) -> ToolResult:
    """Undo/redo availability, or UNKNOWN when the response cannot say.

    The SDK answers an ``UndoRedoState`` (``undoAvailable``/``redoAvailable``,
    ui-bridge ``undo/types.ts``); the runner's own UI answers a
    ``SnapshotUndoContext`` (``canUndo``/``canRedo``), or ``{note: "UndoTracker
    not installed"}`` when it has no tracker (runner
    ``useDebugInspectEvents.ts``). Reading only ``undoAvailable`` reported
    every runner state as "not available".
    """
    result = as_dict(data)
    undo = result.get("undoAvailable", result.get("canUndo"))
    redo = result.get("redoAvailable", result.get("canRedo"))
    if not isinstance(undo, bool) or not isinstance(redo, bool):
        note = f" ({result['note']})" if result.get("note") else ""
        return tool_error(
            f"Undo/redo state UNKNOWN{note}: the response said neither whether "
            "undo nor whether redo is available."
        )
    return text(
        _format_undo_state({**result, "undoAvailable": undo, "redoAvailable": redo})
    )


def _format_undo_state(data: dict[str, Any] | None) -> str:
    """Format UndoRedoState data into LLM-readable text."""
    if not data:
        return "Undo/redo state not available."
    lines: list[str] = ["Undo/Redo State:"]
    undo_available = data.get("undoAvailable", False)
    redo_available = data.get("redoAvailable", False)
    if undo_available:
        desc = data.get("undoDescription")
        depth = data.get("undoDepth")
        line = "  Undo: available"
        if desc:
            line += f" — {desc}"
        if depth is not None:
            line += f" ({depth} steps)"
        lines.append(line)
        undo_stack = data.get("undoStack", [])
        if undo_stack:
            lines.append("  Undo stack (most recent first):")
            for entry in undo_stack[:10]:
                entry_desc = entry.get("description", "?")
                confidence = entry.get("confidence", 0)
                source = entry.get("source", "?")
                lines.append(
                    f"    - {entry_desc} (confidence: {confidence:.1f}, source: {source})"
                )
    else:
        lines.append("  Undo: not available")
    if redo_available:
        desc = data.get("redoDescription")
        depth = data.get("redoDepth")
        line = "  Redo: available"
        if desc:
            line += f" — {desc}"
        if depth is not None:
            line += f" ({depth} steps)"
        lines.append(line)
    else:
        lines.append("  Redo: not available")
    shortcut = data.get("undoShortcut")
    if shortcut:
        lines.append(f"  Undo shortcut: {shortcut}")
    redo_shortcut = data.get("redoShortcut")
    if redo_shortcut:
        lines.append(f"  Redo shortcut: {redo_shortcut}")
    sources = data.get("detectionSources", [])
    if sources:
        lines.append(f"  Detection: {', '.join(sources)}")
    return "\n".join(lines)


CallFn = Callable[[UIBridgeClient], Awaitable[UIBridgeResponse]]


def _state(call: CallFn) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        return _undo_state_result(response.data)

    return handler


def _act(verb: str, past: str, call: CallFn) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        return _undo_redo_result(verb, past, response.data)

    return handler


FAMILY = Family(
    "undo",
    tools=TOOLS,
    handlers={
        "ui_undo_state": _state(lambda client: client.control_undo_state()),
        "ui_undo": _act("Undo", "undone", lambda client: client.control_undo()),
        "ui_redo": _act("Redo", "redone", lambda client: client.control_redo()),
        "sdk_undo_state": _state(lambda client: client.sdk_undo_state()),
        "sdk_undo": _act("Undo", "undone", lambda client: client.sdk_undo()),
        "sdk_redo": _act("Redo", "redone", lambda client: client.sdk_redo()),
    },
)
