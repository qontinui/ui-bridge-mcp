"""Agent-mode views: compact refs, diff tracking, content markers and reply headers."""

from __future__ import annotations

from typing import Any

from .client import FIELD_LIMIT
from .elements import element_state, stated_enabled, stated_visibility
from .results import is_number as _number

# =============================================================================
# Agent Mode: Compact Refs
# =============================================================================


class RefManager:
    """Assigns compact refs (@e1, @e2, ...) to element IDs for agent mode."""

    def __init__(self) -> None:
        self._ref_counter = 0
        self._ref_to_id: dict[str, str] = {}
        self._id_to_ref: dict[str, str] = {}

    def reset(self) -> None:
        """Reset refs. Call at start of each snapshot."""
        self._ref_counter = 0
        self._ref_to_id.clear()
        self._id_to_ref.clear()

    def assign(self, element_id: str) -> str:
        """Assign a compact ref to an element ID."""
        if element_id in self._id_to_ref:
            return self._id_to_ref[element_id]
        self._ref_counter += 1
        ref = f"@e{self._ref_counter}"
        self._ref_to_id[ref] = element_id
        self._id_to_ref[element_id] = ref
        return ref

    def resolve(self, ref_or_id: str) -> str:
        """Resolve @eN to real ID, or pass through if already an ID."""
        if ref_or_id.startswith("@e"):
            resolved = self._ref_to_id.get(ref_or_id)
            if resolved is None:
                raise ValueError(
                    f"Unknown ref {ref_or_id}. Take a new snapshot to refresh refs."
                )
            return resolved
        return ref_or_id


# =============================================================================
# Agent Mode: Snapshot Diffing
# =============================================================================


class DiffTracker:
    """Tracks element state between snapshots for diffing."""

    TRACKED_PROPS = ("visible", "enabled", "focused", "checked", "value", "textContent")

    def __init__(self) -> None:
        self._last_elements: dict[str, dict[str, Any]] | None = None

    def update_and_diff(self, elements: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Store snapshot, return diff against previous (or None if first)."""
        new_map = {el["id"]: el for el in elements if "id" in el}
        diff = None
        if self._last_elements is not None:
            diff = self._compute(self._last_elements, new_map)
        self._last_elements = new_map
        return diff

    def _compute(
        self, old: dict[str, dict[str, Any]], new: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        appeared = [eid for eid in new if eid not in old]
        disappeared = [eid for eid in old if eid not in new]
        modified: list[dict[str, Any]] = []
        for eid in new:
            if eid in old:
                changes = self._prop_changes(old[eid], new[eid])
                if changes:
                    modified.append({"id": eid, "changes": changes})
        return {
            "appeared": appeared,
            "disappeared": disappeared,
            "modified": modified,
        }

    def _prop_changes(
        self, old_el: dict[str, Any], new_el: dict[str, Any]
    ) -> dict[str, Any]:
        old_state = element_state(old_el)
        new_state = element_state(new_el)
        changes: dict[str, Any] = {}
        for prop in self.TRACKED_PROPS:
            old_val = old_state.get(prop)
            new_val = new_state.get(prop)
            if old_val != new_val:
                changes[prop] = {"from": old_val, "to": new_val}
        return changes


# =============================================================================
# Agent Mode: Content Boundary Markers
# =============================================================================

CONTENT_START = "<<CONTENT>>"


CONTENT_END = "<</CONTENT>>"


def sanitize_element_content(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap user-generated content fields in boundary markers."""
    state = element_state(data)
    for field in ("textContent", "innerHTML", "value"):
        if field in state and state[field]:
            state[field] = f"{CONTENT_START}{state[field]}{CONTENT_END}"
    return data


# =============================================================================
# Agent Mode: Output Size Helpers
# =============================================================================


def truncate_field(text: str | None, max_len: int) -> str | None:
    """Truncate a text field to max_len chars."""
    if not text or len(text) <= max_len:
        return text
    return f"{text[:max_len]}... [{len(text)} chars total]"


def format_action_error_info(
    response_data: dict[str, Any] | None, *, bounded: bool = False
) -> str:
    """Extract errorDiff and errorImpact from an action response and format for AI.

    Returns an empty string if no error information is present, or a formatted
    summary of new/resolved errors and UI consequences. A malformed part (an
    ``errorDiff`` or ``errorImpact`` that is not an object, an entry that is not
    one) is skipped, never raised on: the action succeeded and must read so.

    ``bounded`` sets every app-supplied word on one line of at most
    ``FIELD_LIMIT`` characters (``_shown``). The older callers leave it off and
    keep their output as it was.
    """
    if not isinstance(response_data, dict) or not response_data:
        return ""

    def fmt(value: Any) -> Any:
        if not bounded:
            return value
        # Deferred: server imports this module, and owns the one-line renderer.
        from .server import _shown

        return _shown(value, FIELD_LIMIT)

    def event_message(err: dict[str, Any]) -> Any:
        event = err.get("event", {})
        if not isinstance(event, dict):
            return ""
        args = event.get("args")
        msg = event.get(
            "message",
            args[0] if isinstance(args, list) and args else "",
        )
        if isinstance(msg, str) and len(msg) > 200:
            msg = msg[:200] + "..."
        return msg

    parts: list[str] = []

    # Error diff: new vs resolved errors
    error_diff = response_data.get("errorDiff")
    if isinstance(error_diff, dict) and error_diff:
        new_errors = error_diff.get("newErrors", [])
        new_errors = new_errors if isinstance(new_errors, list) else []
        resolved = error_diff.get("resolvedErrors", [])
        resolved = resolved if isinstance(resolved, list) else []
        delta = error_diff.get("errorDelta", 0)
        delta = delta if _number(delta) else 0

        if new_errors or resolved:
            diff_lines: list[str] = []
            if new_errors:
                diff_lines.append(f"  NEW ({len(new_errors)}):")
                for err in new_errors[:5]:  # Cap at 5 to avoid flooding
                    if not isinstance(err, dict):
                        continue
                    severity = err.get("severity", "unknown")
                    reason = err.get("reason", "")
                    msg = event_message(err)
                    diff_lines.append(f"    [{fmt(severity)}] {fmt(msg)}")
                    if reason:
                        diff_lines.append(f"           reason: {fmt(reason)}")
                if len(new_errors) > 5:
                    diff_lines.append(f"    ... and {len(new_errors) - 5} more")
            if resolved:
                diff_lines.append(f"  RESOLVED ({len(resolved)}):")
                for err in resolved[:3]:
                    if not isinstance(err, dict):
                        continue
                    diff_lines.append(f"    {fmt(event_message(err))}")
            if delta != 0:
                diff_lines.append(f"  errorDelta: {'+' if delta > 0 else ''}{delta}")
            parts.append("Error Diff:\n" + "\n".join(diff_lines))

    # Error impact: UI consequences assessment
    error_impact = response_data.get("errorImpact")
    if isinstance(error_impact, dict) and error_impact:
        impact_lines: list[str] = []
        error_info = error_impact.get("error", {})
        if isinstance(error_info, dict) and error_info:
            impact_lines.append(
                f"  error: [{fmt(error_info.get('severity', '?'))}] "
                f"{fmt(error_info.get('message', '?'))}"
            )
        recovery = error_impact.get("recoveryStatus")
        if recovery:
            impact_lines.append(f"  recoveryStatus: {fmt(recovery)}")
        consequences = error_impact.get("uiConsequences", {})
        if isinstance(consequences, dict) and consequences:
            if consequences.get("renderBlocked"):
                impact_lines.append("  RENDER BLOCKED (component tree crashed)")
            if consequences.get("errorBoundaryTriggered"):
                impact_lines.append("  Error boundary triggered")
            removed = consequences.get("elementsRemoved", [])
            if isinstance(removed, list) and removed:
                impact_lines.append(f"  elementsRemoved: {fmt(removed[:10])}")
            added = consequences.get("elementsAdded", [])
            if isinstance(added, list) and added:
                impact_lines.append(f"  elementsAdded: {fmt(added[:10])}")
            disabled = consequences.get("elementsDisabled", [])
            if isinstance(disabled, list) and disabled:
                impact_lines.append(f"  elementsDisabled: {fmt(disabled[:10])}")
            nav = consequences.get("navigationTriggered")
            if nav:
                impact_lines.append(f"  navigationTriggered: {fmt(nav)}")
        if impact_lines:
            parts.append("Error Impact:\n" + "\n".join(impact_lines))

    if not parts:
        return ""
    return "\n\n" + "\n\n".join(parts)


# =============================================================================
# Formatting
# =============================================================================


def format_element_compact(element: dict[str, Any], ref: str) -> str:
    """Single-line compact format for agent mode."""
    elem_id = element.get("id", "?")
    elem_type = element.get("type", "?")
    label = element.get("label", "")
    category = element.get("category", "")
    content_meta = element.get("contentMetadata", {})
    state = element_state(element)
    rect = state.get("rect", {})

    parts = [ref, elem_id, f"({elem_type})"]
    if label:
        parts.append(f'"{label}"')
    if rect:
        parts.append(
            f"[{rect.get('x', 0):.0f},{rect.get('y', 0):.0f} "
            f"{rect.get('width', 0):.0f}x{rect.get('height', 0):.0f}]"
        )

    # Content role for content elements
    if category == "content" and content_meta:
        content_role = content_meta.get("contentRole", "")
        if content_role:
            parts.append(f"content:{content_role}")

    class_name = element.get("className", "")
    if class_name:
        truncated = class_name[:60] + ("..." if len(class_name) > 60 else "")
        parts.append(f'class="{truncated}"')

    flags: list[str] = []
    visible = stated_visibility(state)
    if visible is None:
        flags.append("visibility-unknown")
    elif not visible:
        flags.append("hidden")
    enabled = stated_enabled(state)
    if enabled is None:
        flags.append("enabled-unknown")
    elif not enabled:
        flags.append("disabled")
    if state.get("value"):
        flags.append("has-value")
    if state.get("checked"):
        flags.append("checked")
    if state.get("focused"):
        flags.append("focused")
    if flags:
        parts.append(" ".join(flags))

    return " ".join(parts)


def format_element_summary(element: dict[str, Any]) -> str:
    """Format an element for display."""
    elem_id = element.get("id", "unknown")
    elem_type = element.get("type", "unknown")
    label = element.get("label", "")
    category = element.get("category", "")
    content_meta = element.get("contentMetadata", {})
    state = element_state(element)
    rect = state.get("rect", {})
    visible = stated_visibility(state)
    enabled = stated_enabled(state)

    bounds = ""
    if rect:
        bounds = f" @ ({rect.get('x', 0):.0f}, {rect.get('y', 0):.0f}, {rect.get('width', 0):.0f}x{rect.get('height', 0):.0f})"

    status = []
    if visible is None:
        status.append("visibility unknown")
    elif not visible:
        status.append("hidden")
    if enabled is None:
        status.append("enabled unknown")
    elif not enabled:
        status.append("disabled")
    status_str = f" [{', '.join(status)}]" if status else ""

    # Include content role for content elements
    content_str = ""
    if category == "content" and content_meta:
        content_role = content_meta.get("contentRole", "")
        if content_role:
            content_str = f" [content:{content_role}]"

    class_str = ""
    class_name = element.get("className", "")
    if class_name:
        truncated = class_name[:80] + ("..." if len(class_name) > 80 else "")
        class_str = f" [class: {truncated}]"

    return f"- {elem_id} ({elem_type}): {label}{bounds}{status_str}{content_str}{class_str}"


def format_page_header(page: dict[str, Any]) -> list[str]:
    """Format page/route context as a concise header block."""
    lines: list[str] = []
    title = page.get("title", "")
    url = page.get("url", "")
    if title and url:
        lines.append(f'Page: "{title}" ({url})')
    elif title:
        lines.append(f'Page: "{title}"')
    elif url:
        lines.append(f"Page: {url}")

    route = page.get("route")
    if isinstance(route, dict):
        pattern = route.get("pattern", "")
        params = route.get("params", {})
        if pattern:
            if params:
                param_str = ", ".join(f"{k}={v}" for k, v in params.items())
                lines.append(f"Route: {pattern} ({param_str})")
            else:
                lines.append(f"Route: {pattern}")
        elif page.get("pathname"):
            lines.append(f"Path: {page['pathname']}")
    elif page.get("pathname"):
        lines.append(f"Path: {page['pathname']}")

    page_context = page.get("pageContext")
    if isinstance(page_context, dict):
        name = page_context.get("name", "")
        section = page_context.get("section", "")
        parts = []
        if name:
            parts.append(f"Name: {name}")
        if section:
            parts.append(f"Section: {section}")
        if parts:
            lines.append(", ".join(parts))

    return lines


def format_modal_header(modal_stack: dict[str, Any]) -> list[str]:
    """Format modal/dialog stack as a concise header block."""
    modals = modal_stack.get("modals", [])
    if not modals:
        return []
    lines: list[str] = []
    count = modal_stack.get("count", len(modals))
    blocking = modal_stack.get("hasBlockingModal", False)
    status = "BLOCKING" if blocking else "non-blocking"
    lines.append(f"Modals: {count} active ({status})")
    top = modal_stack.get("topModal")
    if isinstance(top, dict):
        title = top.get("title", top.get("ariaLabel", ""))
        modal_type = top.get("type", "dialog")
        parts = [f"  Top: [{modal_type}]"]
        if title:
            parts.append(f'"{title}"')
        if top.get("escDismiss"):
            parts.append("(ESC to dismiss)")
        if top.get("primaryAction"):
            parts.append(f'action="{top["primaryAction"]}"')
        lines.append(" ".join(parts))
    return lines


def format_toast_header(toasts: dict[str, Any]) -> list[str]:
    """Format toast/notification snapshot as a concise header block."""
    active = toasts.get("active", [])
    recent = toasts.get("recent", [])
    if not active and not recent:
        return []
    lines: list[str] = []
    if active:
        lines.append(f"Toasts: {len(active)} active")
        for t in active[:5]:  # Show at most 5
            level = t.get("level", "unknown")
            msg = t.get("message", "")
            if len(msg) > 80:
                msg = msg[:77] + "..."
            lines.append(f"  [{level}] {msg}")
    if recent:
        lines.append(f"Recent toasts: {len(recent)} dismissed")
        for t in recent[:3]:  # Show at most 3 recent
            level = t.get("level", "unknown")
            msg = t.get("message", "")
            if len(msg) > 80:
                msg = msg[:77] + "..."
            lines.append(f"  [{level}] {msg} (dismissed)")
    return lines


def format_relationship_header(relationships: dict[str, Any]) -> list[str]:
    """Format element relationships as a concise header block."""
    rels = relationships.get("relationships", [])
    count = relationships.get("count", len(rels))
    if not rels:
        return []
    lines: list[str] = []
    by_origin = relationships.get("byOrigin", {})
    origin_parts = []
    for origin in ("declared", "aria", "html"):
        n = by_origin.get(origin, 0)
        if n:
            origin_parts.append(f"{n} {origin}")
    origin_str = ", ".join(origin_parts) if origin_parts else str(count)
    lines.append(f"Relationships: {count} ({origin_str})")
    for r in rels[:10]:  # Show at most 10
        source = r.get("sourceId", "?")
        target = r.get("targetId", "?")
        rel_type = r.get("type", "?")
        origin = r.get("origin", "")
        origin_tag = f" [{origin}]" if origin else ""
        lines.append(f"  {source} --{rel_type}--> {target}{origin_tag}")
    if count > 10:
        lines.append(f"  +{count - 10} more relationships")
    return lines


def format_drag_drop_header(drag_drop: dict[str, Any]) -> list[str]:
    """Format drag source & drop zone discovery as a concise header block."""
    sources = drag_drop.get("dragSources", [])
    zones = drag_drop.get("dropZones", [])
    counts = drag_drop.get("count", {})
    source_count = counts.get("dragSources", len(sources))
    zone_count = counts.get("dropZones", len(zones))
    if not sources and not zones:
        return []
    lines: list[str] = []
    by_origin = drag_drop.get("byOrigin", {})
    origin_parts = []
    for origin in ("declared", "aria", "dom"):
        n = by_origin.get(origin, 0)
        if n:
            origin_parts.append(f"{n} {origin}")
    origin_str = f" ({', '.join(origin_parts)})" if origin_parts else ""
    lines.append(f"Drag-Drop: {source_count} sources, {zone_count} zones{origin_str}")
    if sources:
        for s in sources[:8]:
            sid = s.get("id", "?")
            label = s.get("label", "")
            data_type = s.get("dataType", "")
            parts = [f"  drag: {sid}"]
            if data_type:
                parts.append(f"[{data_type}]")
            if label and label != sid:
                label_str = label if len(label) <= 40 else label[:37] + "..."
                parts.append(f'"{label_str}"')
            origin = s.get("origin", "")
            if origin:
                parts.append(f"({origin})")
            lines.append(" ".join(parts))
        if source_count > 8:
            lines.append(f"  +{source_count - 8} more drag sources")
    if zones:
        for z in zones[:8]:
            zid = z.get("id", "?")
            label = z.get("label", "")
            effect = z.get("effect", "")
            is_sortable = z.get("isSortable", False)
            contained = z.get("containedDragSources", [])
            parts = [f"  zone: {zid}"]
            if is_sortable:
                parts.append("[sortable]")
            if effect:
                parts.append(f"effect={effect}")
            accepts = z.get("accepts")
            if isinstance(accepts, list) and accepts:
                parts.append(f"accepts=[{', '.join(accepts)}]")
            if contained:
                parts.append(f"items={len(contained)}")
            if label and label != zid:
                label_str = label if len(label) <= 40 else label[:37] + "..."
                parts.append(f'"{label_str}"')
            origin = z.get("origin", "")
            if origin:
                parts.append(f"({origin})")
            lines.append(" ".join(parts))
        if zone_count > 8:
            lines.append(f"  +{zone_count - 8} more drop zones")
    return lines


def format_undo_redo_header(undo_redo: dict[str, Any]) -> list[str]:
    """Format undo/redo awareness as a concise header block."""
    undo_available = undo_redo.get("undoAvailable", False)
    redo_available = undo_redo.get("redoAvailable", False)
    if not undo_available and not redo_available:
        return []
    lines: list[str] = []
    parts: list[str] = []
    if undo_available:
        undo_desc = undo_redo.get("undoDescription")
        depth = undo_redo.get("undoDepth")
        undo_str = "Undo: available"
        if undo_desc:
            undo_str += f" ({undo_desc})"
        if depth is not None:
            undo_str += f" [{depth} steps]"
        parts.append(undo_str)
    if redo_available:
        redo_desc = undo_redo.get("redoDescription")
        depth = undo_redo.get("redoDepth")
        redo_str = "Redo: available"
        if redo_desc:
            redo_str += f" ({redo_desc})"
        if depth is not None:
            redo_str += f" [{depth} steps]"
        parts.append(redo_str)
    lines.append(" | ".join(parts))
    return lines
