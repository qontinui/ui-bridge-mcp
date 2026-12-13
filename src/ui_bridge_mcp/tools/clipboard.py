"""The clipboard family: reading and writing the system clipboard's text.

The ``ui_*`` tools go through the runner's own UI (Control mode) and the
``sdk_*`` tools through the connected SDK app.
"""

from __future__ import annotations

from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..results import ToolResult, error_result
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="ui_clipboard_read",
        description="Read the current system clipboard text content (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="ui_clipboard_write",
        description="Write text to the system clipboard (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to write to the clipboard.",
                },
            },
            "required": ["text"],
        },
    ),
    types.Tool(
        name="sdk_clipboard_read",
        description="Read the current system clipboard text content (SDK mode).",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_clipboard_write",
        description="Write text to the system clipboard (SDK mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to write to the clipboard.",
                },
            },
            "required": ["text"],
        },
    ),
)


async def _ui_clipboard_read(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.control_clipboard_read()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    text = data.get("text")
    if text is not None:
        return [types.TextContent(type="text", text=f"Clipboard content:\n{text}")]
    else:
        return [
            types.TextContent(type="text", text="Clipboard is empty (no text content).")
        ]


async def _ui_clipboard_write(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    text = arguments.get("text", "")
    response = await ui_client.control_clipboard_write(text)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(type="text", text=f"Wrote {len(text)} chars to clipboard.")
    ]


async def _sdk_clipboard_read(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_clipboard_read()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    text = data.get("text")
    if text is not None:
        return [types.TextContent(type="text", text=f"Clipboard content:\n{text}")]
    else:
        return [
            types.TextContent(type="text", text="Clipboard is empty (no text content).")
        ]


async def _sdk_clipboard_write(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    text = arguments.get("text", "")
    response = await ui_client.sdk_clipboard_write(text)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(type="text", text=f"Wrote {len(text)} chars to clipboard.")
    ]


FAMILY = Family(
    "clipboard",
    tools=TOOLS,
    handlers={
        "ui_clipboard_read": _ui_clipboard_read,
        "ui_clipboard_write": _ui_clipboard_write,
        "sdk_clipboard_read": _sdk_clipboard_read,
        "sdk_clipboard_write": _sdk_clipboard_write,
    },
)
