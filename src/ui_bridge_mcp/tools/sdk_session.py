"""The SDK session family: connecting to an SDK-integrated app and reading it whole.

``sdk_connect`` and ``sdk_disconnect`` attach the runner to an SDK app by URL,
``sdk_status`` says whether it is attached (an answer with no boolean
``connected`` is UNKNOWN, never "not connected"), and ``sdk_snapshot`` reads
every registered element with the page, modal, toast, relationship, drag-drop
and undo/redo context headers.
"""

from __future__ import annotations

from typing import Any

from mcp import types

from .. import runtime
from ..agent_view import (
    format_drag_drop_header,
    format_element_compact,
    format_element_summary,
    format_modal_header,
    format_page_header,
    format_relationship_header,
    format_toast_header,
    format_undo_redo_header,
    truncate_field,
)
from ..client import UIBridgeClient
from ..elements import element_state
from ..results import ToolResult, as_dict, error_result, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_connect",
        description="""Connect to an SDK-integrated web app.

Provide the app's URL to establish a connection. The runner will discover
the SDK endpoints and begin tracking UI elements.

Example: Connect to qontinui-web at http://localhost:3001""",
        inputSchema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The app URL (e.g., 'http://localhost:3001')",
                },
            },
            "required": ["url"],
        },
    ),
    types.Tool(
        name="sdk_disconnect",
        description="Disconnect from the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_status",
        description="""Check SDK app connection status.

Returns whether connected, the app URL, and available capabilities.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_snapshot",
        description="""Get a complete snapshot of the SDK app's UI.

Returns all registered elements with their current state including:
- Element ID, type, and label
- Bounding box (x, y, width, height)
- Visibility and enabled state
- Available actions
- Content metadata (for content elements like headings, paragraphs, badges, etc.)

Use agent_mode=true for compact output with short refs (@e1, @e2).
Use interactive_only=true to exclude content elements.
Use max_elements to limit output size.""",
        inputSchema={
            "type": "object",
            "properties": {
                "include_content": {
                    "type": "boolean",
                    "description": (
                        "Include content (non-interactive) elements like headings, "
                        "paragraphs, badges, metrics, etc. Defaults to true. "
                        "Set to false to only get interactive elements."
                    ),
                    "default": True,
                },
                "agent_mode": {
                    "type": "boolean",
                    "description": (
                        "Compact output with short refs (@e1, @e2). "
                        "Use refs in subsequent actions. "
                        "Full details via sdk_get_element."
                    ),
                    "default": False,
                },
                "interactive_only": {
                    "type": "boolean",
                    "description": (
                        "Only return interactive elements (buttons, inputs, links). "
                        "Excludes static content. Overrides include_content."
                    ),
                    "default": False,
                },
                "max_elements": {
                    "type": "integer",
                    "description": "Max elements to return. Remaining summarized as count.",
                },
                "max_content_length": {
                    "type": "integer",
                    "description": (
                        "Max chars per text field (label, value). "
                        "Longer values truncated."
                    ),
                },
            },
            "required": [],
        },
    ),
)


async def _sdk_connect(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    url = arguments["url"]
    response = await ui_client.sdk_connect(url)
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text=f"Connected to SDK app at {url}")]


async def _sdk_disconnect(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_disconnect()
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text="Disconnected from SDK app")]


async def _sdk_status(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_status()
    if not response.success:
        return tool_error(f"SDK not connected: {response.describe_error()}")
    data = as_dict(response.data)
    connected = data.get("connected")
    if not isinstance(connected, bool):
        return tool_error(
            "SDK connection UNKNOWN: the response carried no boolean "
            f"'connected' (got {connected!r}). This is not 'not connected'."
        )
    # The runner's SdkStatusResponse is camelCase and names it `url`.
    app_url = data.get("url") or data.get("app_url") or "unknown"
    if connected:
        return [types.TextContent(type="text", text=f"SDK connected to {app_url}")]
    else:
        return [types.TextContent(type="text", text="SDK not connected")]


async def _sdk_snapshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    include_content = arguments.get("include_content", True)
    agent_mode = arguments.get("agent_mode", False)
    interactive_only = arguments.get("interactive_only", False)
    max_elements = arguments.get("max_elements")
    max_content_length = arguments.get("max_content_length")

    response = await ui_client.sdk_snapshot(
        include_content=include_content,
    )
    if not response.success:
        return error_result(response)
    data = response.data or {}
    elements = data.get("elements", [])

    # Extract page context if present
    sdk_page_header_lines: list[str] = []
    sdk_page_data = data.get("page")
    if isinstance(sdk_page_data, dict):
        sdk_page_header_lines = format_page_header(sdk_page_data)

    # Extract modal stack if present
    sdk_modal_header_lines: list[str] = []
    sdk_modal_data = data.get("modalStack")
    if isinstance(sdk_modal_data, dict):
        sdk_modal_header_lines = format_modal_header(sdk_modal_data)

    # Extract toast snapshot if present
    sdk_toast_header_lines: list[str] = []
    sdk_toast_data = data.get("toasts")
    if isinstance(sdk_toast_data, dict):
        sdk_toast_header_lines = format_toast_header(sdk_toast_data)

    # Extract relationship context if present
    sdk_rel_header_lines: list[str] = []
    sdk_rel_data = data.get("relationships")
    if isinstance(sdk_rel_data, dict):
        sdk_rel_header_lines = format_relationship_header(sdk_rel_data)

    # Extract drag-drop context if present
    sdk_dnd_header_lines: list[str] = []
    sdk_dnd_data = data.get("dragDrop")
    if isinstance(sdk_dnd_data, dict):
        sdk_dnd_header_lines = format_drag_drop_header(sdk_dnd_data)

    # Extract undo/redo context if present
    sdk_undo_header_lines: list[str] = []
    sdk_undo_data = data.get("undoRedo")
    if isinstance(sdk_undo_data, dict):
        sdk_undo_header_lines = format_undo_redo_header(sdk_undo_data)

    # Feature 2: Interactive-only filtering (overrides include_content)
    if interactive_only:
        elements = [el for el in elements if el.get("category") != "content"]
    elif not include_content:
        elements = [el for el in elements if el.get("category") != "content"]

    # Update diff tracker (SDK mode)
    runtime.sdk_diff_tracker.update_and_diff(elements)

    # Feature 3: Truncate content fields
    if max_content_length:
        for el in elements:
            el["label"] = truncate_field(el.get("label"), max_content_length)
            state = element_state(el)
            for field in ("textContent", "value"):
                if field in state:
                    state[field] = truncate_field(state.get(field), max_content_length)

    # Feature 3: Limit element count
    overflow = 0
    if max_elements and len(elements) > max_elements:
        overflow = len(elements) - max_elements
        elements = elements[:max_elements]

    total_count = len(elements) + overflow

    if agent_mode:
        # Feature 1: Compact refs
        runtime.ref_manager.reset()
        mode_label = "agent mode"
        if interactive_only:
            mode_label += ", interactive only"
        lines = [
            f"SDK Snapshot ({total_count} elements, {mode_label})",
            "",
        ]

        sdk_by_type: dict[str, list[dict[str, Any]]] = {}
        for el in elements:
            el_type = el.get("type", "unknown")
            if el_type not in sdk_by_type:
                sdk_by_type[el_type] = []
            sdk_by_type[el_type].append(el)

        for el_type, els in sorted(sdk_by_type.items()):
            lines.append(f"## {el_type} ({len(els)})")
            for el in els:
                ref = runtime.ref_manager.assign(el.get("id", "?"))
                lines.append(format_element_compact(el, ref))
            lines.append("")
    else:
        lines = [f"SDK Snapshot ({total_count} elements):", ""]
        sdk_by_type = {}
        for el in elements:
            el_type = el.get("type", "unknown")
            if el_type not in sdk_by_type:
                sdk_by_type[el_type] = []
            sdk_by_type[el_type].append(el)
        for el_type, els in sorted(sdk_by_type.items()):
            lines.append(f"## {el_type} ({len(els)})")
            for el in els:
                lines.append(format_element_summary(el))
            lines.append("")

    # Prepend context headers if available
    sdk_header_lines: list[str] = []
    if sdk_page_header_lines:
        sdk_header_lines.extend(sdk_page_header_lines)
    if sdk_modal_header_lines:
        sdk_header_lines.extend(sdk_modal_header_lines)
    if sdk_toast_header_lines:
        sdk_header_lines.extend(sdk_toast_header_lines)
    if sdk_rel_header_lines:
        sdk_header_lines.extend(sdk_rel_header_lines)
    if sdk_dnd_header_lines:
        sdk_header_lines.extend(sdk_dnd_header_lines)
    if sdk_undo_header_lines:
        sdk_header_lines.extend(sdk_undo_header_lines)
    if sdk_header_lines:
        lines = sdk_header_lines + [""] + lines

    if overflow:
        lines.append(f"+{overflow} more elements not shown")

    return [types.TextContent(type="text", text="\n".join(lines))]


FAMILY = Family(
    "sdk_session",
    tools=TOOLS,
    handlers={
        "sdk_connect": _sdk_connect,
        "sdk_disconnect": _sdk_disconnect,
        "sdk_status": _sdk_status,
        "sdk_snapshot": _sdk_snapshot,
    },
)
