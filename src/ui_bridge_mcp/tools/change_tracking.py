"""The change_tracking family: bookmarks, diffs, wait-for-change and the change buffer.

Each tool exists twice: ``ui_*`` drives the runner's own UI (Control mode), and
``sdk_*`` drives the connected SDK app. Twins share one handler only where their
bodies differ in nothing but the client call; ``scoped_diff`` keeps two because
its "no earlier snapshot" text differs by mode.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from mcp import types

from .. import runtime
from ..agent_view import format_action_error_info
from ..client import UIBridgeClient, UIBridgeResponse
from ..diff_render import (
    _categorized_diff_result,
    _change_count,
    _diff_result,
    _diff_summary_result,
    _structured_changes_result,
)
from ..element_action_params import (
    element_action_params,
    execute_with_diff_pointer_properties,
)
from ..results import (
    ToolResult,
    as_dict,
    error_result,
    is_number,
    text,
    tool_error,
)
from ..timeline import format_timeline
from .family import Family, Handler

# predicate_type -> the tool arguments it reads. Any other argument is refused,
# so a wait never runs on a different condition than the caller asked for.
_CHANGE_PREDICATE_ARGS: dict[str, frozenset[str]] = {
    "anyChange": frozenset(),
    "elementAppeared": frozenset({"element_id"}),
    "elementDisappeared": frozenset({"element_id"}),
    "elementChanged": frozenset({"element_id", "property"}),
    "countChanged": frozenset({"min_count"}),
}
# Arguments a predicate_type may leave out.
_CHANGE_PREDICATE_OPTIONAL = frozenset({"min_count"})


_EXECUTE_WITH_DIFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "element_id": {
            "type": "string",
            "description": "Element ID (or @ref) to interact with",
        },
        "action": {
            "type": "string",
            "description": "Action: click, type, focus, etc.",
        },
        "value": {
            "type": "string",
            "description": (
                "Value for type/setValue/select or a registered custom action "
                "(sent as elementAction.params.text for type, params.value "
                "otherwise); refused on built-in actions that read no value"
            ),
        },
        **execute_with_diff_pointer_properties(),
        "settle_timeout": {
            "type": "integer",
            "description": "Max ms to wait for UI to settle (default: 3000)",
        },
        "categorize": {
            "type": "boolean",
            "description": "Whether to categorize the diff (default: true)",
        },
        "summary_budget": {
            "type": "integer",
            "description": "Max chars for budget summary (default: 300)",
        },
        "timeline": {
            "type": "boolean",
            "description": (
                "Record the interaction timeline (default: true). false opts "
                "out: the UI settles through the idle detector alone and no "
                "timeline is returned."
            ),
        },
        "timeline_interval": {
            "type": "integer",
            "description": "Timeline polling interval while settling, ms (SDK default: 100)",
        },
        "expect_states": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Declared UI state ids the action is expected to enter. Each is "
                "answered in the timeline summary: enteredAtMs, "
                "notEnteredWithinMs, activeThroughoutWithinMs, or UNKNOWN. "
                "Requires within_ms and a recorded timeline."
            ),
        },
        "within_ms": {
            "type": "integer",
            "description": (
                "The window (ms from action start) an expected state must be "
                "entered within. Your threshold; the SDK applies none."
            ),
        },
    },
    "required": ["element_id", "action"],
}


# The input of sdk_wait_for_change and ui_wait_for_change. Each predicate_type
# maps onto one ui-bridge ChangePredicate field (see ``_change_predicate``).
_WAIT_FOR_CHANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "predicate_type": {
            "type": "string",
            "enum": list(_CHANGE_PREDICATE_ARGS),
            "description": (
                "What ends the wait. anyChange: any significant change (an "
                "element appeared or disappeared, a significant property "
                "changed, or the URL or page text changed). elementAppeared / "
                "elementDisappeared: the element_id element appeared or "
                "disappeared. elementChanged: element_id's property changed. "
                "countChanged: at least min_count elements appeared."
            ),
        },
        "element_id": {
            "type": "string",
            "description": (
                "Element ID or ref; required by elementAppeared, "
                "elementDisappeared and elementChanged. For elementAppeared and "
                "elementDisappeared it also matches a description substring."
            ),
        },
        "property": {
            "type": "string",
            "description": "Property to watch; required by elementChanged",
        },
        "min_count": {
            "type": "integer",
            "minimum": 1,
            "description": "countChanged: how many elements must appear (default: 1)",
        },
        "timeout": {
            "type": "integer",
            "description": "Max ms to wait (default: 5000)",
        },
        "poll_interval": {
            "type": "integer",
            "description": "Poll interval in ms (default: 200)",
        },
    },
    "required": ["predicate_type"],
}


TOOLS: tuple[types.Tool, ...] = (
    # =========================================================================
    # Change Tracking - SDK Mode
    # =========================================================================
    types.Tool(
        name="sdk_save_bookmark",
        description="Save a snapshot bookmark for later diffing. Captures current UI state.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name (unique identifier)",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="sdk_list_bookmarks",
        description="List all saved snapshot bookmarks.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_delete_bookmark",
        description="Delete a saved bookmark.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to delete",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="sdk_diff_from_bookmark",
        description="Compare current UI state against a saved bookmark. Returns appeared, disappeared, and modified elements.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to diff against",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="sdk_execute_with_diff",
        description="Execute an element action and capture what changed in the UI. Returns before/after diff with categorization, plus the interaction timeline (action -> events -> settled, with a summary whose every value is measured, absent or UNKNOWN).",
        inputSchema=_EXECUTE_WITH_DIFF_SCHEMA,
    ),
    types.Tool(
        name="sdk_wait_for_change",
        description="""Wait until the SDK app's UI changes in the way predicate_type names.

Returns what changed, or an error if the timeout passes first.""",
        inputSchema=_WAIT_FOR_CHANGE_SCHEMA,
    ),
    types.Tool(
        name="sdk_scoped_diff",
        description="Get a diff scoped to a CSS selector region. Optionally diff from a bookmark.",
        inputSchema={
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "description": "CSS selector to scope the diff to",
                },
                "from_bookmark": {
                    "type": "string",
                    "description": "Bookmark name to diff against (optional)",
                },
            },
            "required": ["scope"],
        },
    ),
    types.Tool(
        name="sdk_get_bookmark",
        description="Get a specific bookmark's snapshot data by name.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to retrieve",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="sdk_categorize_last_diff",
        description=(
            "Categorize the last computed diff. Returns category "
            "(no-op, navigation, content-update, data-refresh, error, "
            "modal-dialog, form-validation, state-toggle, loading) and confidence."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_summarize_diff",
        description="Get a budget-aware text summary of UI changes. Summarizes appeared/disappeared/modified elements within a character budget.",
        inputSchema={
            "type": "object",
            "properties": {
                "budget": {
                    "type": "integer",
                    "description": "Max characters for summary (default: 300)",
                },
                "from_bookmark": {
                    "type": "string",
                    "description": "Compare against this bookmark (optional)",
                },
                "include_category": {
                    "type": "boolean",
                    "description": "Include change category header (default: true)",
                },
            },
        },
    ),
    types.Tool(
        name="sdk_structured_changes",
        description="Analyze table and list changes between snapshots. Detects added/removed rows and list items.",
        inputSchema={
            "type": "object",
            "properties": {
                "from_bookmark": {
                    "type": "string",
                    "description": "Compare against this bookmark (optional)",
                },
            },
        },
    ),
    types.Tool(
        name="sdk_change_buffer_enable",
        description="Enable change buffering. All diffs are accumulated until drained.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_change_buffer_disable",
        description="Disable change buffering.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_change_buffer_drain",
        description="Drain the change buffer, returning all accumulated changes since last drain.",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="sdk_change_buffer_size",
        description="Get the current change buffer size and enabled status.",
        inputSchema={"type": "object", "properties": {}},
    ),
    # =========================================================================
    # Change Tracking - Control Mode (Runner's Own UI)
    # =========================================================================
    types.Tool(
        name="ui_save_bookmark",
        description="Save a snapshot bookmark for later diffing in the runner's own UI (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name (unique identifier)",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="ui_list_bookmarks",
        description="List all saved snapshot bookmarks in the runner's own UI (Control mode).",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_delete_bookmark",
        description="Delete a saved bookmark in the runner's own UI (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to delete",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="ui_diff_from_bookmark",
        description="Compare current runner UI state against a saved bookmark (Control mode). Returns appeared, disappeared, and modified elements.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to diff against",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="ui_execute_with_diff",
        description="Execute an element action in the runner's own UI and capture what changed (Control mode). Returns before/after diff with categorization, plus the interaction timeline (action -> events -> settled, with a summary whose every value is measured, absent or UNKNOWN).",
        inputSchema=_EXECUTE_WITH_DIFF_SCHEMA,
    ),
    types.Tool(
        name="ui_wait_for_change",
        description="""Wait until the runner's own UI changes in the way predicate_type names (Control mode).

Returns what changed, or an error if the timeout passes first.""",
        inputSchema=_WAIT_FOR_CHANGE_SCHEMA,
    ),
    types.Tool(
        name="ui_scoped_diff",
        description="Get a diff scoped to a CSS selector region in the runner's own UI (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "description": "CSS selector to scope the diff to",
                },
                "from_bookmark": {
                    "type": "string",
                    "description": "Bookmark name to diff against (optional)",
                },
            },
            "required": ["scope"],
        },
    ),
    types.Tool(
        name="ui_get_bookmark",
        description="Get a specific bookmark's snapshot data by name in the runner's own UI (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Bookmark name to retrieve",
                },
            },
            "required": ["name"],
        },
    ),
    types.Tool(
        name="ui_categorize_last_diff",
        description=(
            "Categorize the last computed diff in the runner's own UI (Control mode). "
            "Returns category and confidence."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_summarize_diff",
        description="Get a budget-aware text summary of runner UI changes (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "budget": {
                    "type": "integer",
                    "description": "Max characters for summary (default: 300)",
                },
                "from_bookmark": {
                    "type": "string",
                    "description": "Compare against this bookmark (optional)",
                },
                "include_category": {
                    "type": "boolean",
                    "description": "Include change category header (default: true)",
                },
            },
        },
    ),
    types.Tool(
        name="ui_structured_changes",
        description="Analyze table and list changes in the runner's own UI (Control mode).",
        inputSchema={
            "type": "object",
            "properties": {
                "from_bookmark": {
                    "type": "string",
                    "description": "Compare against this bookmark (optional)",
                },
            },
        },
    ),
    types.Tool(
        name="ui_change_buffer_enable",
        description="Enable change buffering in the runner's own UI (Control mode).",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_change_buffer_disable",
        description="Disable change buffering in the runner's own UI (Control mode).",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_change_buffer_drain",
        description="Drain the change buffer in the runner's own UI (Control mode).",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="ui_change_buffer_size",
        description="Get the change buffer size and enabled status in the runner's own UI (Control mode).",
        inputSchema={"type": "object", "properties": {}},
    ),
)


def _change_predicate(arguments: dict[str, Any]) -> dict[str, Any] | str:
    """The ui-bridge ``ChangePredicate`` a wait_for_change call asks for.

    ``ChangePredicate`` (ui-bridge ``ai/types.ts``) has one optional field per
    condition, and ``ai/change-tracker.ts`` matchesPredicate reads only those
    fields. These tools used to send ``{"type": "anyChange", ...}``, a key no
    matcher reads, so nothing ever matched and every wait answered by the SDK
    or by the runner's own UI timed out.

    Returns the predicate, or why the arguments cannot be expressed as one.
    """
    kind = arguments["predicate_type"]
    takes = _CHANGE_PREDICATE_ARGS[kind]
    given = {key for key in ("element_id", "property", "min_count") if key in arguments}
    stray = sorted(given - takes)
    if stray:
        return f"predicate_type {kind} does not take {', '.join(stray)}"
    missing = sorted(takes - given - _CHANGE_PREDICATE_OPTIONAL)
    if missing:
        return f"predicate_type {kind} needs {', '.join(missing)}"
    if kind == "anyChange":
        return {"anySignificantChange": True}
    if kind == "countChanged":
        return {"elementCount": {"min": arguments.get("min_count", 1)}}
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    if kind == "elementChanged":
        return {
            "propertyChanged": {
                "elementId": element_id,
                "property": arguments["property"],
            }
        }
    # elementAppeared / elementDisappeared: the field is named for the type.
    return {kind: element_id}


def _wait_for_change_options(arguments: dict[str, Any]) -> dict[str, Any]:
    """The ui-bridge ``WaitForChangeOptions`` (``ai/types.ts``) for a call.

    ``timeout`` is always sent so the documented 5000 ms default holds whoever
    answers: the SDK's own default is 10000 ms. The SDK reads the poll interval
    as ``interval``; the ``pollInterval`` sent before was read by nothing.
    """
    options: dict[str, Any] = {"timeout": arguments.get("timeout", 5000)}
    if "poll_interval" in arguments:
        options["interval"] = arguments["poll_interval"]
    return options


def _wait_for_change_result(data: Any) -> ToolResult:
    """A wait_for_change answer: the change that ended the wait, or a timeout.

    Producers answer a MATCH with success, in one of two shapes:

    - the SDK and the runner's own UI resolve the matching ``SemanticDiff``
      itself (``{summary, changes: {appeared, disappeared, modified}}``,
      ui-bridge ``ai/change-tracker.ts`` waitForChange) and throw on timeout,
      which reaches the tool as a failed request;
    - the browser relay resolves ``{changed: true}`` on any DOM mutation,
      without evaluating the predicate, and ``{changed: false, timedOut: true}``
      on timeout (``react/commandHandlers.ts`` waitForChange).
    """
    result = as_dict(data)
    if result.get("timedOut") is True or result.get("changed") is False:
        return tool_error(
            "Timed out waiting for change: the condition was not met before "
            "the timeout."
        )
    changes = result.get("changes")
    if isinstance(changes, dict):
        lines = [
            f"Change detected! Appeared: {_change_count(changes, 'appeared')}, "
            f"Disappeared: {_change_count(changes, 'disappeared')}, "
            f"Modified: {_change_count(changes, 'modified')}"
        ]
        summary = result.get("summary")
        if isinstance(summary, str) and summary:
            lines.append(summary)
        return [types.TextContent(type="text", text="\n".join(lines))]
    if result.get("changed") is True:
        return [
            types.TextContent(
                type="text",
                text=(
                    "Change detected: the page's DOM changed. This transport ends "
                    "the wait on any DOM mutation; it did not evaluate the "
                    "predicate and sent no diff."
                ),
            )
        ]
    return [
        types.TextContent(
            type="text", text="Change detected. The response carried no diff."
        )
    ]


def _bookmark_deleted_result(name: str, data: Any) -> ToolResult:
    """A bookmark deletion. ``deleted: false`` means no bookmark had that name.

    The SDK and the runner's own UI answer ``{deleted}`` (ui-bridge ``server/
    handlers.ts`` deleteBookmark; runner ``changeTrackingHandler.ts``). The
    browser relay names the outcome ``success`` (``react/commandHandlers.ts``).
    """
    result = as_dict(data)
    deleted = result.get("deleted")
    if not isinstance(deleted, bool):
        deleted = result.get("success")
    if deleted is True:
        return text(f"Bookmark '{name}' deleted.")
    if deleted is False:
        return tool_error(
            f"Bookmark '{name}' was not deleted: no bookmark has that name."
        )
    return tool_error(
        f"Bookmark '{name}': whether it was deleted is UNKNOWN; the response "
        f"carried no boolean 'deleted' (got {deleted!r})."
    )


def _execute_with_diff_request(
    element_id: str, arguments: dict[str, Any]
) -> dict[str, Any] | str:
    """The ``ActionWithDiffRequest`` body (ui-bridge ``ai/types.ts``) for a tool call.

    ``elementAction.params`` comes from ``element_action_params``: ``value`` and
    the pointer arguments (``position``, ``click_count``, ``hold_duration``)
    merged, and omitted when empty. Returns an error message instead, with
    nothing sent, when ``value`` is given for a built-in action in
    ``BUILTIN_ACTIONS_WITHOUT_VALUE``, or a pointer argument for a built-in
    action that does not read it (``POINTER_ARGS``).

    ``timeline`` is always sent, so the tool's default (on) does not depend on
    the producer's. ``expectStates`` / ``withinMs`` are forwarded as given; the
    SDK validates them (and refuses ``expectStates`` with ``timeline: false``).
    """
    body: dict[str, Any] = {
        "elementAction": {
            "elementId": element_id,
            "action": arguments["action"],
        },
        "settleTimeout": arguments.get("settle_timeout", 3000),
        "categorize": arguments.get("categorize", True),
        "summaryBudget": arguments.get("summary_budget", 300),
        "timeline": arguments.get("timeline", True) is not False,
    }
    params = element_action_params(arguments["action"], arguments)
    if isinstance(params, str):
        return params
    if params:
        body["elementAction"]["params"] = params
    if arguments.get("timeline_interval") is not None:
        body["timelineInterval"] = arguments["timeline_interval"]
    if arguments.get("expect_states") is not None:
        body["expectStates"] = arguments["expect_states"]
    if arguments.get("within_ms") is not None:
        body["withinMs"] = arguments["within_ms"]
    return body


def _expected_state_ids(request_body: dict[str, Any]) -> list[str]:
    """The ``expectStates`` ids a request carried, as strings; ``[]`` if none.

    This tool built the request, so it knows exactly what it asked for: no
    ``expectStates`` is an empty request, and any answer is unrequested.
    """
    ids = request_body.get("expectStates")
    if not isinstance(ids, list):
        return []
    return [str(i) for i in ids]


def _is_action_diff_result(data: dict[str, Any]) -> bool:
    """Whether a failure's ``data`` is an ActionDiffResult, not a bare refusal."""
    # Relies on ActionDiffResult's required actionSuccess/diff fields (ai/types.ts).
    return any(key in data for key in ("actionSuccess", "timeline", "diff"))


def _execute_with_diff_failure_text(
    response: UIBridgeResponse,
    timeline_requested: bool,
    *,
    expected_state_ids: list[str] | None,
) -> str:
    """A failed execute-with-diff's text, keeping the timeline the producer recorded.

    A failed action still answers its diff and timeline under ``data``
    (ui-bridge ``ActionDiffResult``): what the UI did around the failure is
    evidence, so it is printed after the error rather than dropped.
    """
    lines = [f"Error: {response.describe_error()}"]
    data = as_dict(response.data)
    if _is_action_diff_result(data):
        # Only an ActionDiffResult ran the action: a requested timeline it
        # lacks is UNKNOWN on failure exactly as on success. Any other ``data``
        # is a refusal unwrapped from a success envelope (the relay's
        # ``{success: false, error, code}``), answered before anything was
        # recorded, so no timeline line is owed.
        lines.extend(
            format_timeline(
                data.get("timeline"),
                requested=timeline_requested,
                expected_state_ids=expected_state_ids,
            )
        )
    return "\n".join(lines)


def _execute_with_diff_result(
    action: str,
    element_id: str,
    data: Any,
    *,
    timeline_requested: bool = True,
    expected_state_ids: list[str] | None,
) -> ToolResult:
    """An execute-with-diff outcome, read from the producer's ``actionSuccess``.

    ``actionSuccess: false`` reaches the tool as a failed request (the runner
    and the relay both lift it). An absent ``actionSuccess`` is the runner's
    ``verdict: "indeterminate"`` case: whether the action happened is UNKNOWN.
    The SDK's diff is a ``SemanticDiff``; the browser relay's is element counts,
    ``{before, after}`` (``react/commandHandlers.ts`` executeWithDiff).

    The timeline summary is printed right after the action outcome, before the
    diff and the budget summary, so a truncated result still carries it.
    """
    result = as_dict(data)
    action_success = result.get("actionSuccess")
    lines = [f"Execute with diff: {action} on {element_id}"]
    if isinstance(action_success, bool):
        lines.append(f"  Action success: {action_success}")
    else:
        lines.append(
            "  Action success: UNKNOWN (the response carried no boolean "
            f"'actionSuccess', got {action_success!r})"
        )
    lines.extend(
        format_timeline(
            result.get("timeline"),
            requested=timeline_requested,
            expected_state_ids=expected_state_ids,
        )
    )
    diff = as_dict(result.get("diff"))
    changes = diff.get("changes")
    if isinstance(changes, dict):
        lines.append(f"  Appeared: {_change_count(changes, 'appeared')}")
        lines.append(f"  Disappeared: {_change_count(changes, 'disappeared')}")
        lines.append(f"  Modified: {_change_count(changes, 'modified')}")
    elif is_number(diff.get("before")) and is_number(diff.get("after")):
        lines.append(
            f"  Elements: {diff['before']} before, {diff['after']} after (this "
            "transport sends counts, not a diff)"
        )
    else:
        lines.append("  Diff: UNKNOWN (the response carried none)")
    categorized = as_dict(result.get("categorized"))
    if categorized:
        confidence = categorized.get("confidence")
        shown = f"{confidence * 100:.0f}%" if is_number(confidence) else "UNKNOWN"
        lines.append(f"  Category: {categorized.get('category')} ({shown})")
    if result.get("budgetSummary"):
        lines.append(f"  Summary: {result['budgetSummary']}")
    if is_number(result.get("durationMs")):
        lines.append(f"  Duration: {result['durationMs']:.0f}ms")
    action_result = result.get("actionResult")
    if isinstance(action_result, dict):
        error_info = format_action_error_info(action_result)
        if error_info:
            lines.append(error_info)
    if action_success is True:
        return text("\n".join(lines))
    return tool_error("\n".join(lines))


Call = Callable[[UIBridgeClient], Awaitable[UIBridgeResponse]]
ArgCall = Callable[[UIBridgeClient, Any], Awaitable[UIBridgeResponse]]


def _save_bookmark(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        bookmark_name = arguments["name"]
        response = await call(ui_client, bookmark_name)
        if not response.success:
            return error_result(response)
        return [
            types.TextContent(
                type="text", text=f"Bookmark '{bookmark_name}' saved successfully."
            )
        ]

    return handler


def _list_bookmarks(call: Call) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        bookmarks: Any = response.data or []
        if not bookmarks:
            return [types.TextContent(type="text", text="No bookmarks saved.")]
        if isinstance(bookmarks, list):
            return [
                types.TextContent(
                    type="text",
                    text=f"Bookmarks: {', '.join(str(b) for b in bookmarks)}",
                )
            ]
        return [types.TextContent(type="text", text=json.dumps(bookmarks, indent=2))]

    return handler


def _delete_bookmark(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        bookmark_name = arguments["name"]
        response = await call(ui_client, bookmark_name)
        if not response.success:
            return error_result(response)
        return _bookmark_deleted_result(bookmark_name, response.data)

    return handler


def _diff_from_bookmark(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        bookmark_name = arguments["name"]
        response = await call(ui_client, bookmark_name)
        if not response.success:
            return error_result(response)
        return _diff_result(
            f"Diff from bookmark '{bookmark_name}'",
            response.data,
            f"Bookmark '{bookmark_name}' was not found.",
        )

    return handler


def _execute_with_diff(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        element_id = runtime.ref_manager.resolve(arguments["element_id"])
        request_body = _execute_with_diff_request(element_id, arguments)
        if isinstance(request_body, str):
            return tool_error(f"Error: {request_body}")
        timeline_requested = request_body["timeline"]
        expected_ids = _expected_state_ids(request_body)
        response = await call(ui_client, request_body)
        if not response.success:
            return tool_error(
                _execute_with_diff_failure_text(
                    response, timeline_requested, expected_state_ids=expected_ids
                )
            )
        return _execute_with_diff_result(
            arguments["action"],
            element_id,
            response.data,
            timeline_requested=timeline_requested,
            expected_state_ids=expected_ids,
        )

    return handler


def _wait_for_change(
    call: Callable[[UIBridgeClient, dict[str, Any], Any], Awaitable[UIBridgeResponse]],
) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        predicate = _change_predicate(arguments)
        if isinstance(predicate, str):
            return tool_error(f"Error: {predicate}")
        response = await call(ui_client, predicate, _wait_for_change_options(arguments))
        if not response.success:
            return error_result(response)
        return _wait_for_change_result(response.data)

    return handler


def _scoped_diff(
    call: Callable[[UIBridgeClient, Any, Any], Awaitable[UIBridgeResponse]],
    no_baseline: str,
) -> Handler:
    """``no_baseline`` is what a scope diff says when no earlier state exists."""

    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        scope = arguments["scope"]
        from_bookmark = arguments.get("from_bookmark")
        response = await call(ui_client, scope, from_bookmark)
        if not response.success:
            return error_result(response)
        return _diff_result(
            f"Scoped diff ('{scope}')",
            response.data,
            (
                f"Bookmark '{from_bookmark}' was not found."
                if from_bookmark
                else no_baseline
            ),
        )

    return handler


def _get_bookmark(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        bookmark_name = arguments["name"]
        response = await call(ui_client, bookmark_name)
        if not response.success:
            return error_result(response)
        data = response.data or {}
        if not data:
            return tool_error(f"Bookmark '{bookmark_name}' not found.")
        elements = data.get("snapshot", {}).get("elements", [])
        return [
            types.TextContent(
                type="text",
                text=f"Bookmark '{bookmark_name}': {len(elements)} elements captured at {data.get('timestamp', '?')}",
            )
        ]

    return handler


def _categorize_last_diff(call: Call) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        return _categorized_diff_result(response.data)

    return handler


def _summarize_diff(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        budget = arguments.get("budget", 300)
        body: dict[str, Any] = {"budget": budget}
        if "from_bookmark" in arguments:
            body["fromBookmark"] = arguments["from_bookmark"]
        if arguments.get("include_category"):
            body["includeCategory"] = True
        response = await call(ui_client, body)
        if not response.success:
            return error_result(response)
        return _diff_summary_result(response.data)

    return handler


def _structured_changes(call: ArgCall) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        body: dict[str, Any] = {}
        if "from_bookmark" in arguments:
            body["fromBookmark"] = arguments["from_bookmark"]
        response = await call(ui_client, body or None)
        if not response.success:
            return error_result(response)
        return _structured_changes_result(response.data)

    return handler


def _buffer_toggle(call: Call, state: str) -> Handler:
    """Enable or disable the change buffer; ``state`` is the past-tense word."""

    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        return [types.TextContent(type="text", text=f"Change buffer {state}.")]

    return handler


def _buffer_drain(call: Call) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        data = response.data or {}
        changes = data.get("changes", [])
        return [
            types.TextContent(
                type="text", text=f"Drained {len(changes)} buffered changes."
            )
        ]

    return handler


def _buffer_size(call: Call) -> Handler:
    async def handler(
        ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        response = await call(ui_client)
        if not response.success:
            return error_result(response)
        data = response.data or {}
        return [
            types.TextContent(
                type="text",
                text=f"Buffer size: {data.get('size', 0)}, enabled: {data.get('enabled', False)}",
            )
        ]

    return handler


FAMILY = Family(
    "change_tracking",
    tools=TOOLS,
    handlers={
        "sdk_save_bookmark": _save_bookmark(lambda c, n: c.sdk_save_bookmark(n)),
        "sdk_list_bookmarks": _list_bookmarks(lambda c: c.sdk_list_bookmarks()),
        "sdk_delete_bookmark": _delete_bookmark(lambda c, n: c.sdk_delete_bookmark(n)),
        "sdk_diff_from_bookmark": _diff_from_bookmark(
            lambda c, n: c.sdk_diff_from_bookmark(n)
        ),
        "sdk_execute_with_diff": _execute_with_diff(
            lambda c, body: c.sdk_execute_with_diff(body)
        ),
        "sdk_wait_for_change": _wait_for_change(
            lambda c, predicate, options: c.sdk_wait_for_change(predicate, options)
        ),
        "sdk_scoped_diff": _scoped_diff(
            lambda c, scope, bookmark: c.sdk_scoped_diff(scope, bookmark),
            "There is no earlier snapshot to diff against: take a "
            "snapshot or pass from_bookmark first.",
        ),
        "sdk_get_bookmark": _get_bookmark(lambda c, n: c.sdk_get_bookmark(n)),
        "sdk_categorize_last_diff": _categorize_last_diff(
            lambda c: c.sdk_categorize_last_diff()
        ),
        "sdk_summarize_diff": _summarize_diff(
            lambda c, body: c.sdk_summarize_diff(body)
        ),
        "sdk_structured_changes": _structured_changes(
            lambda c, body: c.sdk_structured_changes(body)
        ),
        "sdk_change_buffer_enable": _buffer_toggle(
            lambda c: c.sdk_enable_change_buffer(), "enabled"
        ),
        "sdk_change_buffer_disable": _buffer_toggle(
            lambda c: c.sdk_disable_change_buffer(), "disabled"
        ),
        "sdk_change_buffer_drain": _buffer_drain(lambda c: c.sdk_drain_change_buffer()),
        "sdk_change_buffer_size": _buffer_size(lambda c: c.sdk_change_buffer_size()),
        "ui_save_bookmark": _save_bookmark(lambda c, n: c.control_save_bookmark(n)),
        "ui_list_bookmarks": _list_bookmarks(lambda c: c.control_list_bookmarks()),
        "ui_delete_bookmark": _delete_bookmark(
            lambda c, n: c.control_delete_bookmark(n)
        ),
        "ui_diff_from_bookmark": _diff_from_bookmark(
            lambda c, n: c.control_diff_from_bookmark(n)
        ),
        "ui_execute_with_diff": _execute_with_diff(
            lambda c, body: c.control_execute_with_diff(body)
        ),
        "ui_wait_for_change": _wait_for_change(
            lambda c, predicate, options: c.control_wait_for_change(predicate, options)
        ),
        "ui_scoped_diff": _scoped_diff(
            lambda c, scope, bookmark: c.control_scoped_diff(scope, bookmark),
            "The runner's own UI diffs a scope only from a bookmark: "
            "pass from_bookmark.",
        ),
        "ui_get_bookmark": _get_bookmark(lambda c, n: c.control_get_bookmark(n)),
        "ui_categorize_last_diff": _categorize_last_diff(
            lambda c: c.control_categorize_last_diff()
        ),
        "ui_summarize_diff": _summarize_diff(
            lambda c, body: c.control_summarize_diff(body)
        ),
        "ui_structured_changes": _structured_changes(
            lambda c, body: c.control_structured_changes(body)
        ),
        "ui_change_buffer_enable": _buffer_toggle(
            lambda c: c.control_enable_change_buffer(), "enabled"
        ),
        "ui_change_buffer_disable": _buffer_toggle(
            lambda c: c.control_disable_change_buffer(), "disabled"
        ),
        "ui_change_buffer_drain": _buffer_drain(
            lambda c: c.control_drain_change_buffer()
        ),
        "ui_change_buffer_size": _buffer_size(lambda c: c.control_change_buffer_size()),
    },
)
