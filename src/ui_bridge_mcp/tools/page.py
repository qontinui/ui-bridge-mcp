"""The page family: the page summary, a screenshot and navigation.

``sdk_page_summary`` and ``sdk_screenshot`` read the connected SDK app's page;
``sdk_page_refresh``, ``sdk_page_navigate``, ``sdk_page_go_back`` and
``sdk_page_go_forward`` drive its history.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from ..capture import (
    _capture_frame,
    _capture_target,
    _frame_format,
    _unknown_format_text,
)
from ..client import UIBridgeClient
from ..results import ToolResult, error_result, tool_error
from ..screenshot import mime_type_for_format
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_page_summary",
        description="""Get an AI-friendly summary of the current page.

Returns a structured summary of the page layout, navigation,
key elements, and overall state.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_screenshot",
        description="""Capture a screenshot of an SDK app or device through the runner's
POST /ui-bridge/vision/capture route.

Returns the image (the runner's default `claude` contract), with its pixel size and
the runner's cache-key hash.""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
            },
            "required": ["target"],
        },
    ),
    # Page Navigation Tools
    types.Tool(
        name="sdk_page_refresh",
        description="""Refresh the current page in the connected SDK app.

Triggers a full page reload. The UI Bridge connection will
re-establish automatically after the page reloads.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_page_navigate",
        description="""Navigate the connected SDK app to a specific URL.

Changes the page location. Useful for navigating to a different
route or page within the app.""",
        inputSchema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to navigate to (e.g., 'http://localhost:3001/dashboard')",
                },
            },
            "required": ["url"],
        },
    ),
    types.Tool(
        name="sdk_page_go_back",
        description="""Go back in browser history in the connected SDK app.

Equivalent to clicking the browser's back button.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_page_go_forward",
        description="""Go forward in browser history in the connected SDK app.

Equivalent to clicking the browser's forward button.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
)


async def _sdk_page_summary(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_ai_summary()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    summary = data.get("summary", json.dumps(data, indent=2))
    return [types.TextContent(type="text", text=summary)]


async def _sdk_screenshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target
    frame = await _capture_frame(ui_client, target)
    if not isinstance(frame, dict):
        return frame
    shot_format = _frame_format(frame)
    if shot_format is None:
        return tool_error(_unknown_format_text(frame, f"Screenshot of '{target}'"))
    return [
        types.TextContent(
            type="text",
            text=(
                f"Screenshot of '{target}': {frame['width']}x{frame['height']}px "
                f"{shot_format} "
                f"(runner cache key {frame.get('sha256') or 'unknown'})"
            ),
        ),
        types.ImageContent(
            type="image",
            data=frame["base64"],
            mimeType=mime_type_for_format(shot_format),
        ),
    ]


async def _sdk_page_refresh(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_page_refresh()
    if not response.success:
        return error_result(response)
    refreshed = response.data or {}
    if refreshed.get("reloaded") is False:
        # No SDK app connected: the runner answered for its own UI,
        # where a refresh is a deliberate no-op (runner page.rs
        # augment_refresh_response).
        return tool_error(
            "Page was not refreshed: "
            f"{refreshed.get('message') or 'the producer reports reloaded: false'}"
        )
    return [types.TextContent(type="text", text="Page refreshed successfully")]


async def _sdk_page_navigate(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    url = arguments.get("url", "")
    if not url:
        return tool_error("Error: url is required")
    response = await ui_client.sdk_page_navigate(url)
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text=f"Navigated to: {url}")]


async def _sdk_page_go_back(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_page_go_back()
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text="Navigated back")]


async def _sdk_page_go_forward(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_page_go_forward()
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text="Navigated forward")]


FAMILY = Family(
    "page",
    tools=TOOLS,
    handlers={
        "sdk_page_summary": _sdk_page_summary,
        "sdk_screenshot": _sdk_screenshot,
        "sdk_page_refresh": _sdk_page_refresh,
        "sdk_page_navigate": _sdk_page_navigate,
        "sdk_page_go_back": _sdk_page_go_back,
        "sdk_page_go_forward": _sdk_page_go_forward,
    },
)
