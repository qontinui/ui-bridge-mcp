"""The page-eval family: a DOM query (with an optional click) and a JS read.

``ui_query_selector`` and ``ui_page_evaluate`` run in the runner's webview.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..results import ToolResult, as_dict, error_result, is_number, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="ui_query_selector",
        description="""Query DOM elements by CSS selector.

Returns matched elements with tagName, textContent, id, className, visible, and rect.
Optionally perform an action (e.g., "click") on a matched element by index.

Use this to inspect elements by CSS class or to find elements that aren't
registered with the UI Bridge.""",
        inputSchema={
            "type": "object",
            "properties": {
                "selector": {
                    "type": "string",
                    "description": "CSS selector to query (e.g., 'input.bg-bg-tertiary', '#my-id')",
                },
                "action": {
                    "type": "string",
                    "enum": ["click"],
                    "description": "Optional action to perform on the matched element at index",
                },
                "index": {
                    "type": "integer",
                    "description": "Index of matched element to target (0-based). Required if action is specified.",
                },
            },
            "required": ["selector"],
        },
    ),
    types.Tool(
        name="ui_page_evaluate",
        description="""Evaluate a safe JavaScript expression in the runner's webview.

Only property access expressions are allowed (validated by regex on the frontend).
Use this for reading CSS computed styles, custom properties, or element state.

Examples:
- getComputedStyle(document.documentElement).getPropertyValue('--my-custom-prop')
- document.querySelector('input').value
- window.innerWidth""",
        inputSchema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "JavaScript expression to evaluate (property access only)",
                },
            },
            "required": ["expression"],
        },
    ),
)


async def _query_selector(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    selector = arguments.get("selector", "")
    action = arguments.get("action")
    index = arguments.get("index")
    response = await ui_client.control_query_selector(
        selector=selector, action=action, index=index
    )
    if not response.success:
        return error_result(response)
    matched = as_dict(response.data).get("count")
    clicked_index = 0 if index is None else index
    if action == "click" and is_number(matched) and clicked_index >= matched:
        return tool_error(
            f"Nothing clicked: '{selector}' matched {matched} element(s), "
            f"so there is no element at index {clicked_index}."
        )
    return [
        types.TextContent(
            type="text",
            text=json.dumps(response.data, indent=2, default=str),
        )
    ]


async def _page_evaluate(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    expression = arguments.get("expression", "")
    response = await ui_client.control_page_evaluate(expression)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=json.dumps(response.data, indent=2, default=str),
        )
    ]


FAMILY = Family(
    "page_eval",
    tools=TOOLS,
    handlers={
        "ui_query_selector": _query_selector,
        "ui_page_evaluate": _page_evaluate,
    },
)
