"""MCP Server for UI Bridge - enables AI to inspect and interact with UI elements.

This server provides tools for:
- Inspecting UI element positions, bounds, and state
- Interacting with elements (click, type, focus)
- Working with both the runner's own UI (Control mode) and SDK-integrated apps (SDK mode)
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from . import runtime
from .agent_view import (
    format_action_error_info,
    format_drag_drop_header,
    format_element_compact,
    format_element_summary,
    format_modal_header,
    format_page_header,
    format_relationship_header,
    format_toast_header,
    format_undo_redo_header,
    sanitize_element_content,
    truncate_field,
)
from .capture import _native_capture_result
from .element_action_params import (
    DRAG_POINT_PROPERTIES,
    describe_sent,
    drag_point_params,
    pointer_params,
    pointer_properties,
)
from .elements import element_state
from .results import ToolResult
from .results import as_dict as _as_dict
from .results import error_result as _error_result
from .results import is_number as _number
from .results import text as _text
from .results import tool_error as _tool_error
from .tools import registry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# MCP Server instance
server = Server("ui-bridge-mcp")



def _format_fill_result(data: dict[str, Any]) -> str:
    """Render a ``FillResult`` (ui-bridge ``core/types.ts``)."""
    fields = _as_dict(data.get("fields"))
    filled = data.get("filledCount")
    errors = data.get("errorCount")
    total = filled + errors if _number(filled) and _number(errors) else len(fields)
    lines = [
        f"Fill result: {filled if _number(filled) else 'UNKNOWN'}/{total} fields set"
    ]
    failed = {
        k: _as_dict(v)
        for k, v in fields.items()
        if _as_dict(v).get("success") is not True
    }
    if failed:
        lines.append("Failed fields:")
        for field_id, outcome in failed.items():
            lines.append(f"  {field_id}: {outcome.get('error') or 'no error message'}")
    # A field that was set can still fail validation: the SDK says so in
    # `validationError`, the runner's own UI in `error`.
    invalid = {
        k: _as_dict(v).get("validationError") or _as_dict(v).get("error")
        for k, v in fields.items()
        if k not in failed
    }
    invalid = {k: v for k, v in invalid.items() if v}
    if invalid:
        lines.append("Validation errors:")
        for field_id, message in invalid.items():
            lines.append(f"  {field_id}: {message}")
    return "\n".join(lines)


def _fill_form_result(requested: dict[str, Any], data: Any) -> ToolResult:
    """A form fill: every requested field set, or which were not.

    The SDK and the runner's own UI answer a ``FillResult``; one with
    ``success: false`` reaches the tool as a failed request (see the fill
    tools). The browser relay answers ``{filledFields, totalFields}`` and does
    not name the fields it could not find (``react/commandHandlers.ts``
    fillForm), so those are worked out from the request.
    """
    result = _as_dict(data)
    if result.get("success") is True and isinstance(result.get("fields"), dict):
        return _text(_format_fill_result(result))
    filled_fields = result.get("filledFields")
    if isinstance(filled_fields, list):
        missing = [name for name in requested if name not in filled_fields]
        text = f"Fill result: {len(filled_fields)}/{len(requested)} fields set"
        if missing:
            return _tool_error(f"{text}\n  Not found: {', '.join(missing)}")
        return _text(text)
    return _tool_error(
        "Fill result UNKNOWN: the response said neither which fields were set "
        "nor whether the fill succeeded."
    )


def _format_forms_response(data: dict[str, Any] | None) -> str:
    """Format FormsResponse data into LLM-readable text."""
    if not data:
        return "No form data available."

    forms = data.get("forms", [])
    summary = data.get("summary", "")

    if not forms:
        return "No forms detected on the page."

    lines = [f"Forms: {summary}", ""]

    for form in forms:
        form_id = form.get("id", "unknown")
        purpose = form.get("purpose", "")
        # ui-bridge ai/types.ts FormAnalysis: isValid is a required boolean,
        # so an absent one is UNKNOWN, never valid.
        is_valid = form.get("isValid")
        is_dirty = form.get("isDirty", False)
        submit_btn = form.get("submitButton")

        status_parts = []
        if is_valid is False:
            status_parts.append("INVALID")
        elif not isinstance(is_valid, bool):
            status_parts.append("validity UNKNOWN")
        if is_dirty:
            status_parts.append("dirty")
        status = f" [{', '.join(status_parts)}]" if status_parts else ""

        header = f"Form: {form_id}"
        if purpose:
            header += f" ({purpose})"
        header += status
        lines.append(header)

        fields = form.get("fields", [])
        for field in fields:
            fid = field.get("id", "?")
            label = field.get("label", fid)
            ftype = field.get("type", "text")
            value = field.get("value", "")
            required = field.get("required", False)
            valid = field.get("valid")
            error = field.get("error")
            checked = field.get("checked")
            dirty = field.get("isDirty", False)
            placeholder = field.get("placeholder")

            # Build field line
            parts = [f"  {label} ({ftype})"]

            # Value display
            if checked is not None:
                parts.append(f"checked={checked}")
            elif value:
                display_val = value if len(value) <= 60 else value[:57] + "..."
                parts.append(f'"{display_val}"')
            elif placeholder:
                parts.append(f"[placeholder: {placeholder}]")
            else:
                parts.append("[empty]")

            # Flags
            flags = []
            if required:
                flags.append("required")
            if dirty:
                flags.append("dirty")
            if valid is False:
                flags.append("INVALID")
            elif not isinstance(valid, bool):
                flags.append("validity UNKNOWN")
            if flags:
                parts.append(f"[{', '.join(flags)}]")

            # Error message
            if error:
                parts.append(f"ERROR: {error}")

            lines.append(" | ".join(parts))

        if submit_btn:
            lines.append(f"  Submit: {submit_btn}")
        lines.append("")

    return "\n".join(lines)


def _format_form_diff_response(data: dict[str, Any] | None) -> str:
    """Format form diff response into LLM-readable text."""
    if not data:
        return "No diff data available."

    summary = data.get("summary", "")
    changed = data.get("changed", [])
    added = data.get("added", [])
    removed = data.get("removed", [])

    lines: list[str] = []

    if summary:
        lines.append(summary)
        lines.append("")

    if not changed and not added and not removed:
        lines.append("No form changes detected.")
        return "\n".join(lines)

    if changed:
        lines.append("Changed fields:")
        for field in changed:
            field_id = field.get("id", field.get("fieldId", "?"))
            label = field.get("label", field_id)
            before_val = field.get("before", "")
            after_val = field.get("after", "")
            lines.append(f'  {label}: "{before_val}" -> "{after_val}"')
        lines.append("")

    if added:
        lines.append("Added fields:")
        for field in added:
            if isinstance(field, dict):
                field_id = field.get("id", field.get("fieldId", "?"))
                label = field.get("label", field_id)
                lines.append(f"  {label}")
            else:
                lines.append(f"  {field}")
        lines.append("")

    if removed:
        lines.append("Removed fields:")
        for field in removed:
            if isinstance(field, dict):
                field_id = field.get("id", field.get("fieldId", "?"))
                label = field.get("label", field_id)
                lines.append(f"  {label}")
            else:
                lines.append(f"  {field}")
        lines.append("")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Tool Definitions
# -----------------------------------------------------------------------------

# The tools not yet moved into a family module (plan 2026-12-07-ui-bridge-mcp-
# server-py-splits-into-tool-family-modules). Families leave from the end of this
# list, so the registry's tools are always the served list's tail.
_INLINE_TOOLS = [
    # Health check
    types.Tool(
        name="ui_health",
        description="Check if the qontinui-runner is running and accessible.",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    # Control Mode Tools
    types.Tool(
        name="ui_snapshot",
        description="""Get a complete snapshot of the runner's UI (Control mode).

Returns all registered elements with their current state including:
- Element ID, type, and label
- Bounding box (x, y, width, height)
- Visibility and enabled state
- Available actions (click, type, focus, etc.)

Use agent_mode=true for compact output with short refs (@e1, @e2).
Use interactive_only=true to exclude content elements.
Use max_elements to limit output size.""",
        inputSchema={
            "type": "object",
            "properties": {
                "agent_mode": {
                    "type": "boolean",
                    "description": (
                        "Compact output with short refs (@e1, @e2). "
                        "Use refs in subsequent actions. "
                        "Full details via ui_get_element."
                    ),
                    "default": False,
                },
                "interactive_only": {
                    "type": "boolean",
                    "description": (
                        "Only return interactive elements (buttons, inputs, links). "
                        "Excludes static content."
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
        name="ui_discover",
        description="""Trigger element discovery in the runner's UI.

Call this if elements aren't showing up in ui_snapshot - it forces
a fresh registration of all interactive elements.""",
        inputSchema={
            "type": "object",
            "properties": {
                "interactive_only": {
                    "type": "boolean",
                    "description": "Only discover interactive elements (buttons, inputs, etc.)",
                    "default": False,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="ui_get_element",
        description="""Get detailed information about a specific UI element.

Returns the element's full state including bounds, visibility,
enabled state, text content, and available actions.
Accepts refs like @e1 from agent_mode snapshots.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID or agent ref (e.g., '@e1', 'sidebar-nav-item-settings')",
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
        name="ui_click",
        description="""Click an element in the runner's UI.

Use ui_snapshot first to find the element_id you want to click.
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
        name="ui_type",
        description="""Type text into an input element in the runner's UI.

Use ui_snapshot first to find the element_id of the input field.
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
        name="ui_focus",
        description="Focus an element in the runner's UI.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to focus",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_blur",
        description="Remove focus from an element in the runner's UI.",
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
        name="ui_hover",
        description=(
            "Hover over an element in the runner's UI."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to hover over",
                },
                **pointer_properties("hover"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_double_click",
        description=(
            "Double-click an element in the runner's UI."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to double-click",
                },
                **pointer_properties("doubleClick"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_right_click",
        description=(
            "Right-click an element in the runner's UI."
            " Pass position to aim at a point inside the element, such as on a canvas."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to right-click",
                },
                **pointer_properties("rightClick"),
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_clear",
        description="Clear the value of an input element in the runner's UI.",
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
        name="ui_select",
        description="Select an option in a dropdown/select element in the runner's UI.",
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
                "by_label": {
                    "type": "boolean",
                    "description": "Select by label text instead of value",
                    "default": False,
                },
            },
            "required": ["element_id", "value"],
        },
    ),
    types.Tool(
        name="ui_scroll",
        description="Scroll within an element in the runner's UI.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID to scroll",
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
        name="ui_check",
        description="Check a checkbox element in the runner's UI.",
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
        name="ui_uncheck",
        description="Uncheck a checkbox element in the runner's UI.",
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
        name="ui_toggle",
        description="Toggle a checkbox element in the runner's UI.",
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
        name="ui_set_value",
        description="Set the value of an input element directly in the runner's UI.",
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
        name="ui_drag",
        description="""Drag an element to a target in the runner's UI.

Drag from source element to target element or position. Give exactly one of
target_element_id and target_position; source_offset and target_offset aim at a
point inside the source and target elements.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The source element's registered ID to drag",
                },
                "target_element_id": {
                    "type": "string",
                    "description": (
                        "The target element's registered ID to drop on. Give "
                        "exactly one of this and target_position."
                    ),
                },
                **DRAG_POINT_PROPERTIES,
                "steps": {
                    "type": "number",
                    "description": "Number of intermediate mousemove steps (default: 10)",
                },
                "hold_delay": {
                    "type": "number",
                    "description": "Delay in ms before first move (default: 100)",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_submit",
        description="Submit the form containing the element in the runner's UI.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID (element or its parent form)",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="ui_reset",
        description="Reset the form containing the element in the runner's UI.",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "The element's registered ID (element or its parent form)",
                },
            },
            "required": ["element_id"],
        },
    ),
    # SDK Mode Tools - External SDK-Integrated Apps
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
    types.Tool(
        name="sdk_forms",
        description="""Get form state from the connected SDK app.

Returns structured data about all forms on the page:
- Form fields with current values, labels, and types
- Validation errors (detected via HTML5 API, ARIA, CSS heuristics)
- Required fields and constraint attributes (pattern, min/max, length)
- Dirty state (whether fields have been modified)
- Submit button identification
- Form purpose inference (Login, Registration, Search, etc.)

Use this to understand form state before filling, to verify field values
after typing, and to detect validation errors after submission.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="ui_forms",
        description="""Get form state from the runner's own UI (Control mode).

Same as sdk_forms but for the runner's React frontend.
Returns forms, fields, values, validation errors, and dirty state.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_fill_form",
        description="""Fill multiple form fields atomically in the connected SDK app.

Accepts a map of field IDs to values and sets each field with proper event
dispatching (change, input events). Use sdk_forms first to discover field IDs.

Returns per-field success/failure results with any validation errors.""",
        inputSchema={
            "type": "object",
            "properties": {
                "fields": {
                    "type": "object",
                    "description": (
                        "Map of element ID to value. Values can be strings, "
                        "booleans (for checkboxes), or string arrays (for multi-select)."
                    ),
                },
                "triggerValidation": {
                    "type": "boolean",
                    "description": (
                        "Whether to trigger validation after filling. Defaults to true."
                    ),
                    "default": True,
                },
                "clearFirst": {
                    "type": "boolean",
                    "description": (
                        "Whether to clear existing values before filling. "
                        "Defaults to true."
                    ),
                    "default": True,
                },
            },
            "required": ["fields"],
        },
    ),
    types.Tool(
        name="ui_fill_form",
        description="""Fill multiple form fields atomically in the runner's own UI (Control mode).

Same as sdk_fill_form but for the runner's React frontend.
Accepts a map of field IDs to values and sets each field with proper event dispatching.
Returns per-field success/failure results.""",
        inputSchema={
            "type": "object",
            "properties": {
                "fields": {
                    "type": "object",
                    "description": (
                        "Map of element ID to value. Values can be strings, "
                        "booleans (for checkboxes), or string arrays (for multi-select)."
                    ),
                },
                "triggerValidation": {
                    "type": "boolean",
                    "description": (
                        "Whether to trigger validation after filling. Defaults to true."
                    ),
                    "default": True,
                },
                "clearFirst": {
                    "type": "boolean",
                    "description": (
                        "Whether to clear existing values before filling. "
                        "Defaults to true."
                    ),
                    "default": True,
                },
            },
            "required": ["fields"],
        },
    ),
    types.Tool(
        name="sdk_form_snapshot",
        description="""Capture a snapshot of all form state in the connected SDK app.

Returns a FormSnapshot with all forms and their field states (values,
validation, dirty flags). Use before and after an action, then pass both
snapshots to sdk_form_diff to see what changed.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="ui_form_snapshot",
        description="""Capture a snapshot of all form state in the runner's own UI (Control mode).

Same as sdk_form_snapshot but for the runner's React frontend.
Returns a FormSnapshot to use with ui_form_diff.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_form_diff",
        description="""Compare two form snapshots to see what changed in the connected SDK app.

Pass the 'before' and 'after' snapshots from sdk_form_snapshot. Returns a
diff showing changed fields with before/after values, added/removed fields,
and a human-readable summary.""",
        inputSchema={
            "type": "object",
            "properties": {
                "before": {
                    "type": "object",
                    "description": "The before snapshot from sdk_form_snapshot.",
                },
                "after": {
                    "type": "object",
                    "description": "The after snapshot from sdk_form_snapshot.",
                },
            },
            "required": ["before", "after"],
        },
    ),
    types.Tool(
        name="ui_form_diff",
        description="""Compare two form snapshots to see what changed in the runner's own UI.

Same as sdk_form_diff but for the runner's React frontend.
Pass the 'before' and 'after' snapshots from ui_form_snapshot.""",
        inputSchema={
            "type": "object",
            "properties": {
                "before": {
                    "type": "object",
                    "description": "The before snapshot from ui_form_snapshot.",
                },
                "after": {
                    "type": "object",
                    "description": "The after snapshot from ui_form_snapshot.",
                },
            },
            "required": ["before", "after"],
        },
    ),
]

TOOLS = [*_INLINE_TOOLS, *registry.TOOLS]


@server.list_tools()  # type: ignore
async def list_tools() -> list[types.Tool]:
    """List available UI Bridge tools."""
    return TOOLS


@server.call_tool()  # type: ignore
async def call_tool(name: str, arguments: dict[str, Any]) -> ToolResult:
    """Handle tool calls. A failure is returned via ``_tool_error`` (isError)."""
    ui_client = runtime.get_client()

    try:
        handler = registry.DISPATCH.get(name)
        if handler is not None:
            return await handler(ui_client, name, arguments)

        # Health check
        if name == "ui_health":
            response = await ui_client.health()
            if response.success:
                return [
                    types.TextContent(
                        type="text", text="Runner is healthy and accessible."
                    )
                ]
            else:
                return _tool_error(
                    f"Runner not accessible: {response.describe_error()}"
                )

        # Control Mode Tools
        elif name == "ui_snapshot":
            agent_mode = arguments.get("agent_mode", False)
            interactive_only = arguments.get("interactive_only", False)
            max_elements = arguments.get("max_elements")
            max_content_length = arguments.get("max_content_length")

            response = await ui_client.control_snapshot()
            if not response.success:
                return _error_result(response)

            data = response.data or {}
            fallback = await asyncio.to_thread(_native_capture_result, data)
            if fallback is not None:
                return fallback
            elements = data.get("elements", [])

            # Extract page context if present
            page_header_lines: list[str] = []
            page_data = data.get("page")
            if isinstance(page_data, dict):
                page_header_lines = format_page_header(page_data)

            # Extract modal stack if present
            modal_header_lines: list[str] = []
            modal_data = data.get("modalStack")
            if isinstance(modal_data, dict):
                modal_header_lines = format_modal_header(modal_data)

            # Extract toast snapshot if present
            toast_header_lines: list[str] = []
            toast_data = data.get("toasts")
            if isinstance(toast_data, dict):
                toast_header_lines = format_toast_header(toast_data)

            # Extract relationship context if present
            rel_header_lines: list[str] = []
            rel_data = data.get("relationships")
            if isinstance(rel_data, dict):
                rel_header_lines = format_relationship_header(rel_data)

            # Extract drag-drop context if present
            dnd_header_lines: list[str] = []
            dnd_data = data.get("dragDrop")
            if isinstance(dnd_data, dict):
                dnd_header_lines = format_drag_drop_header(dnd_data)

            # Extract undo/redo context if present
            undo_header_lines: list[str] = []
            undo_data = data.get("undoRedo")
            if isinstance(undo_data, dict):
                undo_header_lines = format_undo_redo_header(undo_data)

            # Feature 2: Interactive-only filtering
            if interactive_only:
                elements = [el for el in elements if el.get("category") != "content"]

            # Update diff tracker (control mode)
            runtime.control_diff_tracker.update_and_diff(elements)

            # Feature 3: Truncate content fields
            if max_content_length:
                for el in elements:
                    el["label"] = truncate_field(el.get("label"), max_content_length)
                    state = element_state(el)
                    for field in ("textContent", "value"):
                        if field in state:
                            state[field] = truncate_field(
                                state.get(field), max_content_length
                            )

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
                lines = [f"UI Snapshot ({total_count} elements, {mode_label})", ""]

                by_type: dict[str, list[dict[str, Any]]] = {}
                for el in elements:
                    el_type = el.get("type", "unknown")
                    if el_type not in by_type:
                        by_type[el_type] = []
                    by_type[el_type].append(el)

                for el_type, els in sorted(by_type.items()):
                    lines.append(f"## {el_type} ({len(els)})")
                    for el in els:
                        ref = runtime.ref_manager.assign(el.get("id", "?"))
                        lines.append(format_element_compact(el, ref))
                    lines.append("")
            else:
                lines = [f"UI Snapshot ({total_count} elements):", ""]
                by_type = {}
                for el in elements:
                    el_type = el.get("type", "unknown")
                    if el_type not in by_type:
                        by_type[el_type] = []
                    by_type[el_type].append(el)

                for el_type, els in sorted(by_type.items()):
                    lines.append(f"## {el_type} ({len(els)})")
                    for el in els:
                        lines.append(format_element_summary(el))
                    lines.append("")

            # Prepend context headers if available
            header_lines: list[str] = []
            if page_header_lines:
                header_lines.extend(page_header_lines)
            if modal_header_lines:
                header_lines.extend(modal_header_lines)
            if toast_header_lines:
                header_lines.extend(toast_header_lines)
            if rel_header_lines:
                header_lines.extend(rel_header_lines)
            if dnd_header_lines:
                header_lines.extend(dnd_header_lines)
            if undo_header_lines:
                header_lines.extend(undo_header_lines)
            if header_lines:
                lines = header_lines + [""] + lines

            if overflow:
                lines.append(f"+{overflow} more elements not shown")

            return [types.TextContent(type="text", text="\n".join(lines))]

        elif name == "ui_discover":
            interactive_only = arguments.get("interactive_only", False)
            response = await ui_client.control_discover(interactive_only)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text",
                    text="Element discovery completed. Use ui_snapshot to see results.",
                )
            ]

        elif name == "ui_get_element":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            max_content_length = arguments.get("max_content_length")
            response = await ui_client.control_get_element(element_id)
            if not response.success:
                return _error_result(response)
            result_data = response.data or {}
            # Feature 5: Content boundary markers
            sanitize_element_content(result_data)
            # Feature 3: Truncate content fields
            if max_content_length:
                state = element_state(result_data)
                for field in ("textContent", "innerHTML", "value"):
                    if field in state:
                        state[field] = truncate_field(
                            state.get(field), max_content_length
                        )
            return [
                types.TextContent(type="text", text=json.dumps(result_data, indent=2))
            ]

        elif name == "ui_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("click", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.control_action(element_id, "click", pointer)
            if not response.success:
                return _error_result(response)
            msg = f"Clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_type":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            text = arguments["text"]
            response = await ui_client.control_type(element_id, text)
            if not response.success:
                return _error_result(response)
            msg = f"Typed '{text}' into element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_focus":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_focus(element_id)
            if not response.success:
                return _error_result(response)
            msg = f"Focused element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_blur":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "blur")
            if not response.success:
                return _error_result(response)
            msg = f"Blurred element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_hover":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("hover", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.control_action(element_id, "hover", pointer)
            if not response.success:
                return _error_result(response)
            msg = f"Hovered element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_double_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("doubleClick", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.control_action(
                element_id, "doubleClick", pointer
            )
            if not response.success:
                return _error_result(response)
            msg = f"Double-clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_right_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("rightClick", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.control_action(element_id, "rightClick", pointer)
            if not response.success:
                return _error_result(response)
            msg = f"Right-clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_clear":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "clear")
            if not response.success:
                return _error_result(response)
            msg = f"Cleared element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_select":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            value = arguments["value"]
            params = {"value": value}
            if arguments.get("by_label"):
                params["byLabel"] = True
            response = await ui_client.control_action(element_id, "select", params)
            if not response.success:
                return _error_result(response)
            msg = f"Selected '{value}' in element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_scroll":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            scroll_params: dict[str, Any] = {}
            if "direction" in arguments:
                scroll_params["direction"] = arguments["direction"]
            if "amount" in arguments:
                scroll_params["amount"] = arguments["amount"]
            response = await ui_client.control_action(
                element_id, "scroll", scroll_params
            )
            if not response.success:
                return _error_result(response)
            msg = f"Scrolled element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_check":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "check")
            if not response.success:
                return _error_result(response)
            msg = f"Checked element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_uncheck":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "uncheck")
            if not response.success:
                return _error_result(response)
            msg = f"Unchecked element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_toggle":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "toggle")
            if not response.success:
                return _error_result(response)
            msg = f"Toggled element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_set_value":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            value = arguments["value"]
            response = await ui_client.control_action(
                element_id, "setValue", {"value": value}
            )
            if not response.success:
                return _error_result(response)
            msg = f"Set value '{value}' on element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_drag":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            points = drag_point_params(arguments)
            if isinstance(points, str):
                return _tool_error(f"Error: {points}")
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
            if "hold_delay" in arguments:
                params["holdDelay"] = arguments["hold_delay"]
            response = await ui_client.control_action(element_id, "drag", params)
            if not response.success:
                return _error_result(response)
            msg = f"Dragged {element_id} to {destination}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_submit":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "submit")
            if not response.success:
                return _error_result(response)
            msg = f"Submitted form for element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "ui_reset":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.control_action(element_id, "reset")
            if not response.success:
                return _error_result(response)
            msg = f"Reset form for element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        # SDK Mode Tools
        elif name == "sdk_connect":
            url = arguments["url"]
            response = await ui_client.sdk_connect(url)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(type="text", text=f"Connected to SDK app at {url}")
            ]

        elif name == "sdk_disconnect":
            response = await ui_client.sdk_disconnect()
            if not response.success:
                return _error_result(response)
            return [types.TextContent(type="text", text="Disconnected from SDK app")]

        elif name == "sdk_status":
            response = await ui_client.sdk_status()
            if not response.success:
                return _tool_error(f"SDK not connected: {response.describe_error()}")
            data = _as_dict(response.data)
            connected = data.get("connected")
            if not isinstance(connected, bool):
                return _tool_error(
                    "SDK connection UNKNOWN: the response carried no boolean "
                    f"'connected' (got {connected!r}). This is not 'not connected'."
                )
            # The runner's SdkStatusResponse is camelCase and names it `url`.
            app_url = data.get("url") or data.get("app_url") or "unknown"
            if connected:
                return [
                    types.TextContent(type="text", text=f"SDK connected to {app_url}")
                ]
            else:
                return [types.TextContent(type="text", text="SDK not connected")]

        elif name == "sdk_snapshot":
            include_content = arguments.get("include_content", True)
            agent_mode = arguments.get("agent_mode", False)
            interactive_only = arguments.get("interactive_only", False)
            max_elements = arguments.get("max_elements")
            max_content_length = arguments.get("max_content_length")

            response = await ui_client.sdk_snapshot(
                include_content=include_content,
            )
            if not response.success:
                return _error_result(response)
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
                            state[field] = truncate_field(
                                state.get(field), max_content_length
                            )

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

        elif name == "ui_clipboard_read":
            response = await ui_client.control_clipboard_read()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            text = data.get("text")
            if text is not None:
                return [
                    types.TextContent(type="text", text=f"Clipboard content:\n{text}")
                ]
            else:
                return [
                    types.TextContent(
                        type="text", text="Clipboard is empty (no text content)."
                    )
                ]

        elif name == "ui_clipboard_write":
            text = arguments.get("text", "")
            response = await ui_client.control_clipboard_write(text)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=f"Wrote {len(text)} chars to clipboard."
                )
            ]

        elif name == "sdk_clipboard_read":
            response = await ui_client.sdk_clipboard_read()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            text = data.get("text")
            if text is not None:
                return [
                    types.TextContent(type="text", text=f"Clipboard content:\n{text}")
                ]
            else:
                return [
                    types.TextContent(
                        type="text", text="Clipboard is empty (no text content)."
                    )
                ]

        elif name == "sdk_clipboard_write":
            text = arguments.get("text", "")
            response = await ui_client.sdk_clipboard_write(text)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=f"Wrote {len(text)} chars to clipboard."
                )
            ]

        elif name == "sdk_forms":
            response = await ui_client.sdk_forms()
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=_format_forms_response(response.data)
                )
            ]

        elif name == "ui_forms":
            response = await ui_client.control_forms()
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=_format_forms_response(response.data)
                )
            ]

        elif name == "sdk_fill_form":
            fields = arguments.get("fields", {})
            trigger_validation = arguments.get("triggerValidation", True)
            clear_first = arguments.get("clearFirst", True)
            response = await ui_client.sdk_fill_form(
                fields=fields,
                trigger_validation=trigger_validation,
                clear_first=clear_first,
            )
            if not response.success:
                # A FillResult with success: false (the client lifts it) still
                # names the fields that failed; show them.
                failed_fill = response.data
                if isinstance(failed_fill, dict) and isinstance(
                    failed_fill.get("fields"), dict
                ):
                    return _tool_error(_format_fill_result(failed_fill))
                return _error_result(response)
            return _fill_form_result(fields, response.data)

        elif name == "ui_fill_form":
            fields = arguments.get("fields", {})
            trigger_validation = arguments.get("triggerValidation", True)
            clear_first = arguments.get("clearFirst", True)
            response = await ui_client.control_fill_form(
                fields=fields,
                trigger_validation=trigger_validation,
                clear_first=clear_first,
            )
            if not response.success:
                # A FillResult with success: false (the client lifts it) still
                # names the fields that failed; show them.
                failed_fill = response.data
                if isinstance(failed_fill, dict) and isinstance(
                    failed_fill.get("fields"), dict
                ):
                    return _tool_error(_format_fill_result(failed_fill))
                return _error_result(response)
            return _fill_form_result(fields, response.data)

        elif name == "sdk_form_snapshot":
            response = await ui_client.sdk_form_snapshot()
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(response.data, indent=2),
                )
            ]

        elif name == "ui_form_snapshot":
            response = await ui_client.control_form_snapshot()
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(response.data, indent=2),
                )
            ]

        elif name == "sdk_form_diff":
            before = arguments.get("before", {})
            after = arguments.get("after", {})
            response = await ui_client.sdk_form_diff(before=before, after=after)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=_format_form_diff_response(response.data)
                )
            ]

        elif name == "ui_form_diff":
            before = arguments.get("before", {})
            after = arguments.get("after", {})
            response = await ui_client.control_form_diff(before=before, after=after)
            if not response.success:
                return _error_result(response)
            return [
                types.TextContent(
                    type="text", text=_format_form_diff_response(response.data)
                )
            ]

        else:
            return _tool_error(f"Unknown tool: {name}")

    except Exception as e:
        logger.exception(f"Error calling tool {name}")
        return _tool_error(f"Error: {str(e)}")


async def main() -> None:
    """Run the MCP server."""
    logger.info("Starting UI Bridge MCP server")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def run() -> None:
    """Entry point for the MCP server."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
