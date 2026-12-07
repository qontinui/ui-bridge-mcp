"""Renderers that turn a change/diff payload into a tool reply."""

from __future__ import annotations

from typing import Any

from .agent_view import RefManager
from .results import ToolResult
from .results import as_dict as _as_dict
from .results import is_number as _number
from .results import text as _text
from .results import tool_error as _tool_error


def _change_count(changes: dict[str, Any], key: str) -> str:
    """How many entries a diff lists under ``key``; UNKNOWN when it is no list."""
    value = changes.get(key)
    return str(len(value)) if isinstance(value, list) else "UNKNOWN"


def _diff_result(title: str, data: Any, missing: str) -> ToolResult:
    """A change-tracking diff, or why there is none.

    The SDK and the runner's own UI send a ``SemanticDiff`` (``changes:
    {appeared, disappeared, modified}``, ui-bridge ``ai/types.ts``), or
    ``null`` when there is nothing to diff against; ``missing`` says what that
    means for the calling tool. The browser relay sends only element counts for
    a bookmark diff (``{beforeCount, afterCount}``) and a stub for a scoped
    diff (``{changes: []}``) (``react/commandHandlers.ts``). Neither says what
    changed, so neither is rendered as a diff.
    """
    if data is None:
        return _tool_error(f"{title}: no diff. {missing}")
    result = _as_dict(data)
    changes = result.get("changes")
    if isinstance(changes, dict):
        lines = [
            f"{title}:",
            f"  Appeared: {_change_count(changes, 'appeared')} elements",
            f"  Disappeared: {_change_count(changes, 'disappeared')} elements",
            f"  Modified: {_change_count(changes, 'modified')} elements",
        ]
        appeared = changes.get("appeared")
        if isinstance(appeared, list) and appeared:
            lines.append("  New elements:")
            for element in appeared[:10]:
                el = _as_dict(element)
                label = el.get("description", el.get("elementId", "?"))
                lines.append(f"    - {el.get('type', '?')} '{label}'")
            if len(appeared) > 10:
                lines.append(f"    ... and {len(appeared) - 10} more")
        return _text("\n".join(lines))
    before, after = result.get("beforeCount"), result.get("afterCount")
    if _number(before) and _number(after):
        return _tool_error(
            f"{title}: what changed is UNKNOWN. This transport sends element "
            f"counts, not a diff: {before} elements then, {after} now."
        )
    return _tool_error(
        f"{title}: UNKNOWN; the response carried no diff, so this transport "
        "does not compute one."
    )


# ui-bridge ai/types.ts ChangeCategory: every category the SDK's categorizer
# produces.
_CHANGE_CATEGORIES = frozenset(
    {"navigation", "feedback", "data-update", "ui-state", "loading", "no-op"}
)


def _categorized_diff_result(data: Any) -> ToolResult:
    """A diff categorization. A category outside ``ChangeCategory`` is UNKNOWN.

    ``null`` means there was no diff to categorize. The browser relay answers
    a stub, ``{category: 'unknown'}`` (``react/commandHandlers.ts``), which is
    not a category the SDK produces.
    """
    result = _as_dict(data)
    if not result:
        return _tool_error("No previous diff to categorize.")
    category = result.get("category")
    if category not in _CHANGE_CATEGORIES:
        return _tool_error(
            "Diff category UNKNOWN: the response named no category the SDK "
            f"defines (got {category!r})."
        )
    confidence = result.get("confidence")
    shown = f"{confidence * 100:.0f}%" if _number(confidence) else "UNKNOWN"
    return _text(f"Category: {category} (confidence: {shown})")


# The browser relay answers every summarizeDiff with this fixed text
# (react/commandHandlers.ts): it summarizes no diff. The SDK answers a missing
# diff with an error, NO_DIFF.
_RELAY_SUMMARY_STUB = "No diff data available"


def _diff_summary_result(data: Any) -> ToolResult:
    """A diff summary. No ``summary`` in the response is UNKNOWN, not "No changes"."""
    summary = _as_dict(data).get("summary")
    if summary == _RELAY_SUMMARY_STUB:
        return _tool_error(
            f"Diff summary UNKNOWN: '{_RELAY_SUMMARY_STUB}' is the browser relay's "
            "fixed answer, not a summary of any diff (the SDK answers a missing "
            "diff with NO_DIFF)."
        )
    if isinstance(summary, str):
        return _text(summary or "(empty summary)")
    return _tool_error(
        f"Diff summary UNKNOWN: the response carried no summary (got {summary!r})."
    )


def _structured_changes_result(data: Any) -> ToolResult:
    """A structured-change analysis (``StructuredChangeAnalysis``, ui-bridge ``ai``).

    The browser relay answers a stub, ``{changes: []}``, with no
    ``hasStructuredData`` (``react/commandHandlers.ts``): that is UNKNOWN, not
    "no structured data".
    """
    result = _as_dict(data)
    has_structured = result.get("hasStructuredData")
    if not isinstance(has_structured, bool):
        return _tool_error(
            "Structured change analysis UNKNOWN: the response carried no "
            "'hasStructuredData'; this transport does not analyze structured "
            "changes."
        )
    lines = ["Structured change analysis:", f"  Has structured data: {has_structured}"]
    tables = result.get("tableChanges")
    if isinstance(tables, list) and tables:
        lines.append(f"  Table changes: {len(tables)}")
        for table in tables[:5]:
            t = _as_dict(table)
            lines.append(
                f"    - {t.get('tableId', '?')}: "
                f"+{len(t.get('addedRows') or [])} -{len(t.get('removedRows') or [])} rows"
            )
    lists = result.get("listChanges")
    if isinstance(lists, list) and lists:
        lines.append(f"  List changes: {len(lists)}")
        for listed in lists[:5]:
            lst = _as_dict(listed)
            lines.append(
                f"    - {lst.get('listId', '?')}: "
                f"+{len(lst.get('addedItems') or [])} -{len(lst.get('removedItems') or [])} items"
            )
    return _text("\n".join(lines))


# =============================================================================
# Agent Mode Helper Functions
# =============================================================================


def _format_diff(diff: dict[str, Any], rm: RefManager) -> str:
    """Format a snapshot diff for display."""
    appeared = diff.get("appeared", [])
    disappeared = diff.get("disappeared", [])
    modified = diff.get("modified", [])

    if not appeared and not disappeared and not modified:
        return "No changes detected."

    lines = ["UI Diff:"]

    if appeared:
        refs = []
        for eid in appeared:
            ref = rm._id_to_ref.get(eid)
            refs.append(f"{ref} ({eid})" if ref else eid)
        lines.append(f"Appeared ({len(appeared)}): {', '.join(refs)}")

    if disappeared:
        refs = []
        for eid in disappeared:
            ref = rm._id_to_ref.get(eid)
            refs.append(f"{ref} ({eid})" if ref else eid)
        lines.append(f"Disappeared ({len(disappeared)}): {', '.join(refs)}")

    if modified:
        lines.append(f"Modified ({len(modified)}):")
        for m in modified:
            eid = m["id"]
            ref = rm._id_to_ref.get(eid)
            label = f"  {ref} ({eid})" if ref else f"  {eid}"
            changes = m["changes"]
            change_parts = []
            for prop, vals in changes.items():
                from_val = repr(vals["from"])
                to_val = repr(vals["to"])
                change_parts.append(f"{prop} {from_val} -> {to_val}")
            lines.append(f"{label}: {', '.join(change_parts)}")

    return "\n".join(lines)
