"""The forms family: reading, filling, snapshotting and diffing an app's forms.

Each tool has a ``ui_*`` twin for the runner's own UI (Control mode) and an
``sdk_*`` twin for the connected SDK app. A fill reports every requested field
set, or names the fields that were not; an answer that says neither is UNKNOWN.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..results import ToolResult, as_dict, error_result, is_number, text, tool_error
from .family import Family


def _format_fill_result(data: dict[str, Any]) -> str:
    """Render a ``FillResult`` (ui-bridge ``core/types.ts``)."""
    fields = as_dict(data.get("fields"))
    filled = data.get("filledCount")
    errors = data.get("errorCount")
    total = filled + errors if is_number(filled) and is_number(errors) else len(fields)
    lines = [
        f"Fill result: {filled if is_number(filled) else 'UNKNOWN'}/{total} fields set"
    ]
    failed = {
        k: as_dict(v)
        for k, v in fields.items()
        if as_dict(v).get("success") is not True
    }
    if failed:
        lines.append("Failed fields:")
        for field_id, outcome in failed.items():
            lines.append(f"  {field_id}: {outcome.get('error') or 'no error message'}")
    # A field that was set can still fail validation: the SDK says so in
    # `validationError`, the runner's own UI in `error`.
    invalid = {
        k: as_dict(v).get("validationError") or as_dict(v).get("error")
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
    result = as_dict(data)
    if result.get("success") is True and isinstance(result.get("fields"), dict):
        return text(_format_fill_result(result))
    filled_fields = result.get("filledFields")
    if isinstance(filled_fields, list):
        missing = [name for name in requested if name not in filled_fields]
        summary = f"Fill result: {len(filled_fields)}/{len(requested)} fields set"
        if missing:
            return tool_error(f"{summary}\n  Not found: {', '.join(missing)}")
        return text(summary)
    return tool_error(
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


TOOLS: tuple[types.Tool, ...] = (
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
)


async def _sdk_forms(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_forms()
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text=_format_forms_response(response.data))]


async def _ui_forms(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.control_forms()
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text=_format_forms_response(response.data))]


async def _sdk_fill_form(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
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
            return tool_error(_format_fill_result(failed_fill))
        return error_result(response)
    return _fill_form_result(fields, response.data)


async def _ui_fill_form(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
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
            return tool_error(_format_fill_result(failed_fill))
        return error_result(response)
    return _fill_form_result(fields, response.data)


async def _sdk_form_snapshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_form_snapshot()
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=json.dumps(response.data, indent=2),
        )
    ]


async def _ui_form_snapshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.control_form_snapshot()
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=json.dumps(response.data, indent=2),
        )
    ]


async def _sdk_form_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    before = arguments.get("before", {})
    after = arguments.get("after", {})
    response = await ui_client.sdk_form_diff(before=before, after=after)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(type="text", text=_format_form_diff_response(response.data))
    ]


async def _ui_form_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    before = arguments.get("before", {})
    after = arguments.get("after", {})
    response = await ui_client.control_form_diff(before=before, after=after)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(type="text", text=_format_form_diff_response(response.data))
    ]


FAMILY = Family(
    "forms",
    tools=TOOLS,
    handlers={
        "sdk_forms": _sdk_forms,
        "ui_forms": _ui_forms,
        "sdk_fill_form": _sdk_fill_form,
        "ui_fill_form": _ui_fill_form,
        "sdk_form_snapshot": _sdk_form_snapshot,
        "ui_form_snapshot": _ui_form_snapshot,
        "sdk_form_diff": _sdk_form_diff,
        "ui_form_diff": _ui_form_diff,
    },
)
