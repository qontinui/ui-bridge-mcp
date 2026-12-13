"""The SDK element family: listing, inspecting and acting on an SDK app's elements.

``sdk_elements``, ``sdk_discover`` and ``sdk_get_element`` read the connected
SDK app's registered elements; the per-verb tools (``sdk_click`` …
``sdk_reset``) act on one element. The pointer verbs take their position,
click count and hold duration through ``element_action_params``. Named actions
and step batches are the ``sdk_actions`` family.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from .. import runtime
from ..agent_view import (
    format_action_error_info,
    format_element_compact,
    format_element_summary,
    sanitize_element_content,
    truncate_field,
)
from ..client import UIBridgeClient
from ..element_action_params import (
    DRAG_POINT_PROPERTIES,
    describe_sent,
    drag_point_params,
    pointer_params,
    pointer_properties,
)
from ..elements import element_state, is_content_element, stated_content_role
from ..results import (
    ToolResult,
    as_dict,
    error_result,
    tool_error,
)
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_elements",
        description="""List all registered UI elements in the SDK app.

Returns element IDs, types, labels, and current state.
Supports filtering by content type to find specific kinds of elements.
Use agent_mode=true for compact output with short refs (@e1, @e2).""",
        inputSchema={
            "type": "object",
            "properties": {
                "content_only": {
                    "type": "boolean",
                    "description": (
                        "If true, only return content (non-interactive) elements "
                        "like headings, paragraphs, badges, metrics, etc. "
                        "Defaults to false (returns all elements)."
                    ),
                    "default": False,
                },
                "content_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "heading",
                            "paragraph",
                            "list-item",
                            "table-cell",
                            "table-header",
                            "label",
                            "caption",
                            "blockquote",
                            "code-block",
                            "badge",
                            "status-message",
                            "metric-value",
                            "description-text",
                            "nav-text",
                            "content-generic",
                        ],
                    },
                    "description": (
                        "Filter to elements matching specific content types. "
                        "Example: ['heading', 'badge', 'metric-value'] to find "
                        "headings, badges, and metric values on the page."
                    ),
                },
                "agent_mode": {
                    "type": "boolean",
                    "description": (
                        "Compact output with short refs (@e1, @e2). "
                        "Use refs in subsequent actions."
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
    types.Tool(
        name="sdk_discover",
        description="""Trigger element discovery in the SDK app.

Forces a fresh scan of the page for all UI elements.
Supports filtering to find only interactive or content elements.
Call this if elements aren't showing up in sdk_snapshot or sdk_elements.""",
        inputSchema={
            "type": "object",
            "properties": {
                "interactive_only": {
                    "type": "boolean",
                    "description": (
                        "Only discover interactive elements (buttons, inputs, etc.). "
                        "Defaults to false."
                    ),
                    "default": False,
                },
                "include_content": {
                    "type": "boolean",
                    "description": (
                        "Include content (non-interactive) elements like headings, "
                        "paragraphs, badges, metrics, etc. Defaults to true. "
                        "Ignored if interactive_only is true."
                    ),
                    "default": True,
                },
                "content_roles": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "heading",
                            "body-text",
                            "list-item",
                            "table-cell",
                            "table-header",
                            "label",
                            "caption",
                            "quote",
                            "code",
                            "badge",
                            "status",
                            "metric",
                            "description",
                            "navigation",
                            "generic",
                        ],
                    },
                    "description": (
                        "Filter content elements to these roles. "
                        "Only applies when content elements are included. "
                        "Example: ['heading', 'metric'] to only discover headings and metrics."
                    ),
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_get_element",
        description="""Get detailed information about a specific element.

Returns the element's full state including bounds, visibility,
enabled state, text content, and available actions.
Accepts refs like @e1 from agent_mode snapshots.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID or agent ref (e.g., '@e1')",
                },
                "max_content_length": {
                    "type": "integer",
                    "description": "Max chars per text field. Longer values truncated.",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_click",
        description="""Click an element in the SDK app by its registered ID.

Use sdk_snapshot or sdk_elements first to find the element_id.
Accepts refs like @e1 from agent_mode snapshots.
Pass position to aim at a point inside the element, such as on a canvas.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID or agent ref (@e1)",
                },
                **pointer_properties("click"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_type",
        description="""Type text into an input element in the SDK app.

Use sdk_snapshot first to find the element_id of the input field.
Accepts refs like @e1 from agent_mode snapshots.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID or agent ref (@e1)",
                },
                "text": {
                    "type": "string",
                    "description": "The text to type",
                },
            },
            "required": ["element_id", "text"],
        },
    ),
    types.Tool(
        name="sdk_clear",
        description="Clear an input element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to clear",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_select",
        description="Select an option in a dropdown in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                "value": {
                    "type": "string",
                    "description": "The value to select",
                },
            },
            "required": ["element_id", "value"],
        },
    ),
    types.Tool(
        name="sdk_focus",
        description="Focus an element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_blur",
        description="Remove focus from an element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_hover",
        description=(
            "Hover over an element in the SDK app."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                **pointer_properties("hover"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_double_click",
        description=(
            "Double-click an element in the SDK app."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                **pointer_properties("doubleClick"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_right_click",
        description=(
            "Right-click an element in the SDK app."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                **pointer_properties("rightClick"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_scroll",
        description="Scroll within an element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                "direction": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right"],
                    "description": "Scroll direction",
                },
                "amount": {
                    "type": "number",
                    "description": "Scroll amount in pixels",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_check",
        description="Check a checkbox in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The checkbox element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_uncheck",
        description="Uncheck a checkbox in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The checkbox element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_toggle",
        description="Toggle a checkbox in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The checkbox element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_set_value",
        description="Set the value of an input element directly in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
                "value": {
                    "type": "string",
                    "description": "The value to set",
                },
            },
            "required": ["element_id", "value"],
        },
    ),
    types.Tool(
        name="sdk_drag",
        description=(
            "Drag an element to a target in the SDK app. Give exactly one of "
            "target_element_id and target_position; source_offset and "
            "target_offset aim at a point inside the source and target elements."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The source element's registered ID",
                },
                "target_element_id": {
                    "type": "string",
                    "description": (
                        "The target element's registered ID. Give exactly one "
                        "of this and target_position."
                    ),
                },
                **DRAG_POINT_PROPERTIES,
                "steps": {
                    "type": "number",
                    "description": "Number of intermediate mousemove steps (default: 10)",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_submit",
        description="Submit the form containing the element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_reset",
        description="Reset the form containing the element in the SDK app.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID",
                },
            },
            "required": ["element_id"],
        },
    ),
)


async def _sdk_elements(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    content_only = arguments.get("content_only", False)
    content_types = arguments.get("content_types")
    agent_mode = arguments.get("agent_mode", False)
    max_elements = arguments.get("max_elements")
    max_content_length = arguments.get("max_content_length")

    response = await ui_client.sdk_elements(
        content_only=content_only,
        content_types=content_types,
    )
    if not response.success:
        return error_result(response)
    # qontinui-runner handle_elements answers {success, data: [element,
    # ...]} on both transports; an SDK app's own /control/elements
    # nests them under `elements`. Anything else is UNKNOWN, not an
    # empty page.
    payload = response.data
    raw = payload.get("elements") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return tool_error(
            "Element list UNKNOWN: the response carried no element list "
            f"(got {type(raw).__name__}). This is not 'no elements'."
        )
    elements = [el for el in raw if isinstance(el, dict)]
    unreadable = len(raw) - len(elements)

    # Client-side content filtering as fallback until SDK handlers
    # support the contentOnly/contentTypes parameters natively. Content
    # and roles are read the way the SDK reads them.
    if content_only:
        elements = [el for el in elements if is_content_element(el)]
    unjudged = 0
    if content_types:
        ct_set = set(content_types)
        kept = []
        for el in elements:
            el_type = el.get("type")
            if isinstance(el_type, str) and el_type in ct_set:
                kept.append(el)
                continue
            known, role = stated_content_role(el)
            if not known:
                unjudged += 1
            elif role in ct_set:
                kept.append(el)
        elements = kept

    # Truncate content fields
    if max_content_length:
        for el in elements:
            el["label"] = truncate_field(el.get("label"), max_content_length)
            state = element_state(el)
            for field in ("textContent", "value"):
                if field in state:
                    state[field] = truncate_field(state.get(field), max_content_length)

    # Limit element count
    overflow = 0
    if max_elements and len(elements) > max_elements:
        overflow = len(elements) - max_elements
        elements = elements[:max_elements]

    total_count = len(elements) + overflow
    filters = []
    if content_only:
        filters.append("content only")
    if content_types:
        filters.append(f"filtered: {', '.join(content_types)}")
    filter_desc = f" ({'; '.join(filters)})" if filters else ""
    notes = []
    if unreadable:
        notes.append(f"{unreadable} element(s) were not objects.")
    if unjudged:
        notes.append(
            f"{unjudged} element(s) carried a malformed contentMetadata, "
            "so whether they match the filter is UNKNOWN."
        )
    if not elements and notes:
        return tool_error(
            f"Element list UNKNOWN{filter_desc}: none proven present. {' '.join(notes)}"
        )

    if agent_mode:
        runtime.ref_manager.reset()
        lines = [
            f"SDK Elements ({total_count}){filter_desc} [agent mode]:",
            "",
        ]
        for el in elements:
            ref = runtime.ref_manager.assign(el.get("id", "?"))
            lines.append(format_element_compact(el, ref))
    else:
        lines = [f"SDK Elements ({total_count}){filter_desc}:", ""]
        for el in elements:
            lines.append(format_element_summary(el))

    if overflow:
        lines.append(f"\n+{overflow} more elements not shown")
    for note in notes:
        lines.append(f"\n{note}")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _sdk_discover(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    interactive_only = arguments.get("interactive_only", False)
    include_content = arguments.get("include_content", True)
    content_roles = arguments.get("content_roles")
    response = await ui_client.sdk_discover(
        interactive_only=interactive_only,
        include_content=include_content,
        content_roles=content_roles,
    )
    if not response.success:
        return error_result(response)
    data = response.data or {}
    elements = data.get("elements", [])
    total = data.get("total", len(elements))
    desc_parts = []
    if interactive_only:
        desc_parts.append("interactive only")
    elif not include_content:
        desc_parts.append("excluding content")
    if content_roles:
        desc_parts.append(f"roles: {', '.join(content_roles)}")
    desc = f" ({', '.join(desc_parts)})" if desc_parts else ""
    return [
        types.TextContent(
            type="text",
            text=f"Element discovery completed{desc}. Found {total} elements. "
            "Use sdk_snapshot or sdk_elements to see results.",
        )
    ]


async def _sdk_get_element(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    max_content_length = arguments.get("max_content_length")
    response = await ui_client.sdk_element(element_id)
    if not response.success:
        return error_result(response)
    result_data = response.data or {}
    # Feature 5: Content boundary markers
    sanitize_element_content(result_data)
    # Feature 3: Truncate content fields
    if max_content_length:
        state = element_state(result_data)
        for field in ("textContent", "innerHTML", "value"):
            if field in state:
                state[field] = truncate_field(state.get(field), max_content_length)
    return [types.TextContent(type="text", text=json.dumps(result_data, indent=2))]


async def _sdk_click(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    pointer = pointer_params("click", arguments)
    if isinstance(pointer, str):
        return tool_error(f"Error: {pointer}")
    response = await ui_client.sdk_element_action(element_id, "click", pointer)
    if not response.success:
        return error_result(response)
    msg = f"Clicked element: {element_id}"
    msg += describe_sent(pointer)
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_type(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    text = arguments["text"]
    response = await ui_client.sdk_element_action(element_id, "type", {"text": text})
    if not response.success:
        return error_result(response)
    msg = f"Typed '{text}' into element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_clear(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "clear")
    if not response.success:
        return error_result(response)
    msg = f"Cleared element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_select(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    value = arguments["value"]
    response = await ui_client.sdk_element_action(
        element_id, "select", {"value": value}
    )
    if not response.success:
        return error_result(response)
    msg = f"Selected '{value}' in element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_focus(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "focus")
    if not response.success:
        return error_result(response)
    msg = f"Focused element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_blur(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "blur")
    if not response.success:
        return error_result(response)
    msg = f"Blurred element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_hover(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    pointer = pointer_params("hover", arguments)
    if isinstance(pointer, str):
        return tool_error(f"Error: {pointer}")
    response = await ui_client.sdk_element_action(element_id, "hover", pointer)
    if not response.success:
        return error_result(response)
    msg = f"Hovered element: {element_id}"
    msg += describe_sent(pointer)
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_double_click(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    pointer = pointer_params("doubleClick", arguments)
    if isinstance(pointer, str):
        return tool_error(f"Error: {pointer}")
    response = await ui_client.sdk_element_action(element_id, "doubleClick", pointer)
    if not response.success:
        return error_result(response)
    msg = f"Double-clicked element: {element_id}"
    msg += describe_sent(pointer)
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_right_click(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    pointer = pointer_params("rightClick", arguments)
    if isinstance(pointer, str):
        return tool_error(f"Error: {pointer}")
    response = await ui_client.sdk_element_action(element_id, "rightClick", pointer)
    if not response.success:
        return error_result(response)
    msg = f"Right-clicked element: {element_id}"
    msg += describe_sent(pointer)
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_scroll(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    sdk_scroll_params: dict[str, Any] = {}
    if "direction" in arguments:
        sdk_scroll_params["direction"] = arguments["direction"]
    if "amount" in arguments:
        sdk_scroll_params["amount"] = arguments["amount"]
    response = await ui_client.sdk_element_action(
        element_id, "scroll", sdk_scroll_params or None
    )
    if not response.success:
        return error_result(response)
    msg = f"Scrolled element: {element_id}"
    scroll_info = as_dict(as_dict(response.data).get("scrollInfo"))
    if scroll_info.get("changed") is False:
        # An answer, not a failure: scrolling at the limit is a no-op.
        msg += (
            " (the scroll position did not change: it was already at "
            "the limit, or the element does not scroll)"
        )
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_check(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "check")
    if not response.success:
        return error_result(response)
    msg = f"Checked element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_uncheck(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "uncheck")
    if not response.success:
        return error_result(response)
    msg = f"Unchecked element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_toggle(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "toggle")
    if not response.success:
        return error_result(response)
    msg = f"Toggled element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_set_value(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    value = arguments["value"]
    response = await ui_client.sdk_element_action(
        element_id, "setValue", {"value": value}
    )
    if not response.success:
        return error_result(response)
    msg = f"Set value '{value}' on element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_drag(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    points = drag_point_params(arguments)
    if isinstance(points, str):
        return tool_error(f"Error: {points}")
    params = {}
    if arguments.get("target_element_id") is not None:
        target_id = runtime.ref_manager.resolve(arguments["target_element_id"])
        params["target"] = {"elementId": target_id}
        destination = target_id
    else:
        point = arguments["target_position"]
        destination = f"client point ({point['x']}, {point['y']})"
    params.update(points)
    if "steps" in arguments:
        params["steps"] = arguments["steps"]
    response = await ui_client.sdk_element_action(element_id, "drag", params)
    if not response.success:
        return error_result(response)
    msg = f"Dragged {element_id} to {destination}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_submit(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "submit")
    if not response.success:
        return error_result(response)
    msg = f"Submitted form for element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_reset(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    response = await ui_client.sdk_element_action(element_id, "reset")
    if not response.success:
        return error_result(response)
    msg = f"Reset form for element: {element_id}"
    msg += format_action_error_info(response.data)
    return [types.TextContent(type="text", text=msg)]


FAMILY = Family(
    "sdk_elements",
    tools=TOOLS,
    handlers={
        "sdk_elements": _sdk_elements,
        "sdk_discover": _sdk_discover,
        "sdk_get_element": _sdk_get_element,
        "sdk_click": _sdk_click,
        "sdk_type": _sdk_type,
        "sdk_clear": _sdk_clear,
        "sdk_select": _sdk_select,
        "sdk_focus": _sdk_focus,
        "sdk_blur": _sdk_blur,
        "sdk_hover": _sdk_hover,
        "sdk_double_click": _sdk_double_click,
        "sdk_right_click": _sdk_right_click,
        "sdk_scroll": _sdk_scroll,
        "sdk_check": _sdk_check,
        "sdk_uncheck": _sdk_uncheck,
        "sdk_toggle": _sdk_toggle,
        "sdk_set_value": _sdk_set_value,
        "sdk_drag": _sdk_drag,
        "sdk_submit": _sdk_submit,
        "sdk_reset": _sdk_reset,
    },
)
