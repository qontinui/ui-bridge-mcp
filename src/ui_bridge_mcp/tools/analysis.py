"""The analysis family: page data, regions and structure, and a cross-app compare.

``sdk_analyze_data``, ``sdk_analyze_regions`` and ``sdk_analyze_structured_data``
read the connected SDK app's page; ``sdk_cross_app_compare`` snapshots two apps
in turn and scores how closely the target matches the source.
"""

from __future__ import annotations

from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..elements import element_state
from ..results import ToolResult, error_result, is_number, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_analyze_data",
        description="""Extract labeled data values from the connected SDK app's page.

Returns each data-bearing element with its label, raw value, normalized value,
and classified data type (text, number, currency, date, email, etc.).
Useful for understanding what data is displayed on the page.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_analyze_regions",
        description="""Segment the connected SDK app's page into semantic regions.

Returns detected regions (header, navigation, sidebar, main-content, footer,
form, table, card, modal, toolbar) with their bounding boxes and element IDs.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_analyze_structured_data",
        description="""Extract tables and lists from the connected SDK app's page.

Detects grid-like spatial arrangements as tables (with column headers and rows)
and repeating element patterns as lists (with field schemas and items).""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_cross_app_compare",
        description="""Compare two SDK-integrated apps side by side.

Connects to source and target apps sequentially, captures semantic snapshots
from both, then runs a full cross-app comparison analysis.

Returns a report with scores (0-1) for:
- Data completeness: how many source fields exist in target
- Format alignment: whether matching fields use the same display format
- Presentation alignment: layout similarity (grid, hierarchy, density)
- Navigation parity: how many nav items are matched
- Action parity: whether matched elements have the same interactions
- Overall score: weighted combination

Also compares content elements between apps:
- Headings: matched, changed, source-only, target-only
- Metrics: matched values, changed values, missing metrics
- Statuses/badges: matched, changed indicators
- Labels: matched, source-only, target-only
- Tables: column structure, row counts, cell value differences
- Heading hierarchy: heading level distribution differences

Returns a prioritized list of issues (errors, warnings, info) including
content differences.

Set include_components=true to also fetch and compare registered components
(state keys, actions) between the two apps.

Example: Compare Runner (localhost:1420) with qontinui-web (localhost:3001)""",
        inputSchema={
            "type": "object",
            "properties": {
                "source_url": {
                    "type": "string",
                    "description": "URL of the source app (e.g., 'http://localhost:1420')",
                },
                "target_url": {
                    "type": "string",
                    "description": "URL of the target app (e.g., 'http://localhost:3001')",
                },
                "include_components": {
                    "type": "boolean",
                    "description": "Also fetch and compare registered components between apps",
                    "default": False,
                },
            },
            "required": ["source_url", "target_url"],
        },
    ),
)


def _percent(value: Any) -> str:
    """A 0-1 score as a percentage; UNKNOWN when the producer sent none."""
    return f"{value:.0%}" if is_number(value) else "UNKNOWN"


def _normalize_components(raw: Any) -> list[dict[str, Any]]:
    """Normalize component data to ComponentInfo shape.

    ControlSnapshot components have {id, name, actions}.
    ComponentInfo also needs type and stateKeys.
    """
    if not isinstance(raw, list):
        return []
    result: list[dict[str, Any]] = []
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        result.append(
            {
                "id": comp.get("id", ""),
                "name": comp.get("name", comp.get("id", "")),
                "type": comp.get("type", "component"),
                "stateKeys": comp.get("stateKeys", list(element_state(comp).keys())),
                "actions": comp.get("actions", []),
            }
        )
    return result


async def _analyze_data(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_ai_analyze_data()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    values = data.get("values", {})
    lines = [f"Page Data ({len(values)} values extracted):", ""]
    for label, info in values.items():
        raw = info.get("rawValue", "")
        dtype = info.get("dataType", "unknown")
        lines.append(f"- {label}: {raw} ({dtype})")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _analyze_regions(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_ai_analyze_regions()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    regions = data.get("regions", [])
    lines = [f"Page Regions ({len(regions)} detected):", ""]
    for r in regions:
        rtype = r.get("type", "unknown")
        label = r.get("label", "")
        elem_count = len(r.get("elementIds", []))
        conf = r.get("confidence", 0)
        lines.append(
            f"- {label} ({rtype}): {elem_count} elements, confidence={conf:.2f}"
        )
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _analyze_structured_data(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_ai_analyze_structured_data()
    if not response.success:
        return error_result(response)
    data = response.data or {}
    tables = data.get("tables", [])
    lists = data.get("lists", [])
    lines = [f"Structured Data ({len(tables)} tables, {len(lists)} lists):", ""]
    for t in tables:
        cols = t.get("columns", [])
        rows = t.get("rows", [])
        headers = [c.get("header", "") for c in cols]
        lines.append(
            f"Table: {t.get('label', 'untitled')} ({len(cols)} cols, {len(rows)} rows)"
        )
        lines.append(f"  Columns: {', '.join(headers)}")
    for lst in lists:
        items = lst.get("items", [])
        lines.append(f"List: {lst.get('label', 'untitled')} ({len(items)} items)")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _cross_app_compare(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    source_url = arguments["source_url"]
    target_url = arguments["target_url"]
    include_components = arguments.get("include_components", False)

    # Step 1: Connect to source and get snapshot
    connect_resp = await ui_client.sdk_connect(source_url)
    if not connect_resp.success:
        return tool_error(
            f"Error connecting to source {source_url}: {connect_resp.describe_error()}"
        )

    source_snap_resp = await ui_client.sdk_ai_snapshot()
    if not source_snap_resp.success:
        return tool_error(
            f"Error getting source snapshot: {source_snap_resp.describe_error()}"
        )
    source_snapshot = source_snap_resp.data

    # Optionally fetch source components
    source_components = None
    if include_components:
        comp_resp = await ui_client.sdk_components()
        if comp_resp.success and comp_resp.data:
            raw = (
                comp_resp.data
                if isinstance(comp_resp.data, list)
                else comp_resp.data.get("components", comp_resp.data)
            )
            source_components = _normalize_components(raw)

    # Step 2: Connect to target and get snapshot
    connect_resp = await ui_client.sdk_connect(target_url)
    if not connect_resp.success:
        return tool_error(
            f"Error connecting to target {target_url}: {connect_resp.describe_error()}"
        )

    target_snap_resp = await ui_client.sdk_ai_snapshot()
    if not target_snap_resp.success:
        return tool_error(
            f"Error getting target snapshot: {target_snap_resp.describe_error()}"
        )
    target_snapshot = target_snap_resp.data

    # Optionally fetch target components
    target_components = None
    if include_components:
        comp_resp = await ui_client.sdk_components()
        if comp_resp.success and comp_resp.data:
            raw = (
                comp_resp.data
                if isinstance(comp_resp.data, list)
                else comp_resp.data.get("components", comp_resp.data)
            )
            target_components = _normalize_components(raw)

    # Step 3: Build comparison request body and run comparison
    compare_body: dict[str, Any] = {
        "sourceSnapshot": source_snapshot,
        "targetSnapshot": target_snapshot,
    }
    if source_components is not None and target_components is not None:
        compare_body["sourceComponents"] = source_components
        compare_body["targetComponents"] = target_components

    compare_resp = await ui_client._request(
        "POST",
        "/ui-bridge/sdk/ai/analyze/cross-app-compare",
        compare_body,
    )
    if not compare_resp.success:
        return tool_error(f"Error comparing: {compare_resp.describe_error()}")

    data = compare_resp.data or {}
    scores = data.get("scores")
    if not isinstance(scores, dict):
        # The browser relay answers a stub with no scores
        # (react/commandHandlers.ts crossAppCompare).
        return tool_error(
            "Cross-app comparison UNKNOWN: the response carried no "
            "scores; this transport does not compare apps."
        )
    issues = data.get("issues", [])
    summary = data.get("summary", "")
    components = data.get("components")
    content_comparison = data.get("contentComparison")

    lines = [
        "Cross-App Comparison Report",
        f"Source: {source_url}",
        f"Target: {target_url}",
        "",
        "Scores:",
        f"  Data completeness:      {_percent(scores.get('dataCompleteness'))}",
        f"  Format alignment:       {_percent(scores.get('formatAlignment'))}",
        f"  Presentation alignment: {_percent(scores.get('presentationAlignment'))}",
        f"  Navigation parity:      {_percent(scores.get('navigationParity'))}",
        f"  Action parity:          {_percent(scores.get('actionParity'))}",
        f"  Overall score:          {_percent(scores.get('overallScore'))}",
    ]

    if components:
        matches = components.get("matches", [])
        src_only = components.get("sourceOnly", [])
        tgt_only = components.get("targetOnly", [])
        lines.append("")
        lines.append(
            f"Components ({len(matches)} matched, {len(src_only)} source-only, {len(tgt_only)} target-only):"
        )
        for m in matches[:10]:
            src_name = m.get("source", {}).get("name", "?")
            tgt_name = m.get("target", {}).get("name", "?")
            conf = m.get("confidence", 0)
            missing_keys = m.get("stateKeyDiff", {}).get("missing", [])
            missing_actions = m.get("actionDiff", {}).get("missing", [])
            notes = []
            if missing_keys:
                notes.append(f"missing keys: {', '.join(missing_keys)}")
            if missing_actions:
                notes.append(f"missing actions: {', '.join(missing_actions)}")
            note_str = f" ({'; '.join(notes)})" if notes else ""
            lines.append(f"  {src_name} <-> {tgt_name} ({conf:.0%}){note_str}")

    # Content comparison section
    if content_comparison:
        lines.append("")
        lines.append("Content Comparison:")

        # Headings
        headings = content_comparison.get("headings", {})
        h_matched = headings.get("matched", [])
        h_src_only = headings.get("sourceOnly", [])
        h_tgt_only = headings.get("targetOnly", [])
        h_changed = headings.get("changed", [])

        if h_matched or h_src_only or h_tgt_only or h_changed:
            lines.append(
                f"  Headings ({len(h_matched)} matched, "
                f"{len(h_changed)} changed, "
                f"{len(h_src_only)} source-only, "
                f"{len(h_tgt_only)} target-only):"
            )
            for h in h_matched[:5]:
                level_str = f" (h{h.get('level', '?')})" if h.get("level") else ""
                lines.append(f'    = "{h.get("source", "")}"{level_str}')
            for h in h_changed[:5]:
                lines.append(
                    f'    ~ "{h.get("source", "")}" -> "{h.get("target", "")}"'
                )
            for h in h_src_only[:5]:
                lines.append(f'    - "{h}" (source only)')
            for h in h_tgt_only[:5]:
                lines.append(f'    + "{h}" (target only)')

        # Metrics
        metrics = content_comparison.get("metrics", {})
        m_matched = metrics.get("matched", [])
        m_changed = metrics.get("changed", [])
        m_src_only = metrics.get("sourceOnly", [])
        m_tgt_only = metrics.get("targetOnly", [])

        if m_matched or m_changed or m_src_only or m_tgt_only:
            lines.append(
                f"  Metrics ({len(m_matched)} matched, "
                f"{len(m_changed)} changed, "
                f"{len(m_src_only)} source-only, "
                f"{len(m_tgt_only)} target-only):"
            )
            for m in m_matched[:5]:
                lines.append(
                    f'    = "{m.get("label", "")}": {m.get("sourceValue", "")}'
                )
            for m in m_changed[:10]:
                lines.append(
                    f'    ~ "{m.get("label", "")}": '
                    f'"{m.get("sourceValue", "")}" -> "{m.get("targetValue", "")}"'
                )
            for label in m_src_only[:5]:
                lines.append(f'    - "{label}" (source only)')
            for label in m_tgt_only[:5]:
                lines.append(f'    + "{label}" (target only)')

        # Statuses
        statuses = content_comparison.get("statuses", {})
        s_matched = statuses.get("matched", [])
        s_changed = statuses.get("changed", [])

        if s_matched or s_changed:
            lines.append(
                f"  Statuses ({len(s_matched)} matched, {len(s_changed)} changed):"
            )
            for s in s_matched[:5]:
                lines.append(
                    f'    = "{s.get("label", "")}": {s.get("sourceStatus", "")}'
                )
            for s in s_changed[:10]:
                lines.append(
                    f'    ~ "{s.get("label", "")}": '
                    f'"{s.get("sourceStatus", "")}" -> "{s.get("targetStatus", "")}"'
                )

        # Labels
        labels = content_comparison.get("labels", {})
        l_matched = labels.get("matched", [])
        l_src_only = labels.get("sourceOnly", [])
        l_tgt_only = labels.get("targetOnly", [])

        if l_src_only or l_tgt_only:
            lines.append(
                f"  Labels ({len(l_matched)} matched, "
                f"{len(l_src_only)} source-only, "
                f"{len(l_tgt_only)} target-only):"
            )
            for label in l_src_only[:5]:
                lines.append(f'    - "{label}" (source only)')
            for label in l_tgt_only[:5]:
                lines.append(f'    + "{label}" (target only)')

        # Tables
        tables = content_comparison.get("tables", [])
        if tables:
            lines.append(f"  Tables ({len(tables)} compared):")
            for t in tables[:5]:
                src_label = t.get("sourceLabel", "?")
                col_match = (
                    "columns match"
                    if t.get("columnsMatch", False)
                    else "columns differ"
                )
                src_rows = t.get("sourceRowCount", 0)
                tgt_rows = t.get("targetRowCount", 0)
                cell_diffs = len(t.get("cellDifferences", []))
                lines.append(
                    f'    "{src_label}": {col_match}, '
                    f"{src_rows} vs {tgt_rows} rows, "
                    f"{cell_diffs} cell diff(s)"
                )
                src_only_cols = t.get("sourceOnlyColumns", [])
                tgt_only_cols = t.get("targetOnlyColumns", [])
                if src_only_cols:
                    lines.append(
                        f"      Source-only columns: {', '.join(src_only_cols)}"
                    )
                if tgt_only_cols:
                    lines.append(
                        f"      Target-only columns: {', '.join(tgt_only_cols)}"
                    )

        # Heading hierarchy
        hierarchy = content_comparison.get("headingHierarchy", [])
        if hierarchy:
            diffs = [
                h
                for h in hierarchy
                if h.get("sourceCount", 0) != h.get("targetCount", 0)
            ]
            if diffs:
                lines.append("  Heading Hierarchy Differences:")
                for h in diffs:
                    lines.append(
                        f"    h{h.get('level', '?')}: "
                        f"{h.get('sourceCount', 0)} (source) vs "
                        f"{h.get('targetCount', 0)} (target)"
                    )

        # Content parity score
        content_parity = content_comparison.get("contentParity", 0)
        lines.append(f"  Content parity: {content_parity:.0%}")

    lines.append("")
    lines.append(f"Issues ({len(issues)}):")
    for issue in issues[:20]:
        severity = issue.get("severity", "info").upper()
        desc = issue.get("description", "")
        lines.append(f"  [{severity}] {desc}")

    if len(issues) > 20:
        lines.append(f"  ... and {len(issues) - 20} more issues")

    lines.append("")
    lines.append(summary)

    return [types.TextContent(type="text", text="\n".join(lines))]


FAMILY = Family(
    "analysis",
    tools=TOOLS,
    handlers={
        "sdk_analyze_data": _analyze_data,
        "sdk_analyze_regions": _analyze_regions,
        "sdk_analyze_structured_data": _analyze_structured_data,
        "sdk_cross_app_compare": _cross_app_compare,
    },
)
