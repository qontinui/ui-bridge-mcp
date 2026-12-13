"""The design family: computed styles, responsive and state checks, the design
audit and review, image audit, quality evaluation and baseline diffs.

Every tool except ``ui_audit_images`` reads the connected SDK app.

Size: about 1,590 lines, past the ~1,500 the server.py split set for the
modules it created. Kept whole on purpose: the bulk is the audit, style and
responsive renderers, and every one of them is called only from this family's
handlers, mostly ``sdk_design_audit``/``sdk_design_review``. Moving them to a
module of their own would split one reply's reading from its rendering without
removing a single dependency. Split it when a tool family of its own emerges
from it, not to meet the line count.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from .. import runtime
from ..client import UIBridgeClient
from ..diff_render import _change_count
from ..media_projection import (
    image_assertions,
    project_audit_snapshot,
    unread_image_ids,
)
from ..results import (
    ToolResult,
    as_dict,
    as_list,
    count_or_unknown,
    error_result,
    is_number,
    tool_error,
)
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_design_styles",
        description="""Get extended computed styles (~40 CSS properties) for element(s) in the connected SDK app.

Returns layout, typography, visual, and effect properties. Optionally includes
interaction state variations (hover, focus, active, disabled) showing style diffs.

Use this to inspect how an element is actually styled.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "Element ID to inspect. If omitted, returns styles for all elements.",
                },
                "include_state_variations": {
                    "type": "boolean",
                    "description": "Also capture hover/focus/active/disabled style variations.",
                    "default": False,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_design_state_styles",
        description="""Get styles across interaction states for an element.

On web: dispatches synthetic events to trigger hover, focus, active, disabled states.
On native (React Native): returns pressed, focused, disabled state variations from
declarative style overrides. Hover and active are not applicable on mobile.

Returns a diff showing which properties change in each state.
Useful for verifying hover effects, focus rings, pressed feedback, etc.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "Element ID to inspect.",
                },
                "states": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["hover", "focus", "active", "disabled", "pressed"],
                    },
                    "description": "Which states to capture. Defaults to all.",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_design_responsive",
        description="""Capture design snapshots at multiple viewport widths.

On web: constrains the document width to simulate responsive breakpoints.
@media queries are NOT re-evaluated (the window keeps its real width); the
output reports the method, mediaQueriesReevaluated, timedOut and framesSkipped.
On native (React Native): returns a single snapshot at the current device
screen dimensions (RN cannot constrain screen width at runtime).

Preset viewports (web only): mobile (375px), tablet (768px), desktop (1280px), wide (1920px).
Or provide custom viewports as a label→width mapping.""",
        inputSchema={
            "type": "object",
            "properties": {
                "viewports": {
                    "type": "object",
                    "description": 'Custom viewports as {"label": width_px}. Defaults to mobile/tablet/desktop/wide.',
                    "additionalProperties": {"type": "integer"},
                },
                "element_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only include these elements. Defaults to all.",
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_design_audit",
        description="""Run a design audit: against a style guide when one is loaded or provided, else the SDK's built-in heuristics.

With a guide (loaded with sdk_design_load_guide, or passed inline as
`guide`), validates element computed styles against the guide's tokens and
rules. Returns the folded outcome -- passed, failed or unknown; unknown is
NOT passed (no result, a rule with no constraints, an unresolved token, or
a value the element does not carry), with its codes -- the outcome counts,
the not-passed counts per severity, and the rows that did not pass
(element, rule, open constraints), bounded by the SDK's maxResults; a
truncated list says so. An older SDK's report (passedCount/failedCount, no
outcome) is returned as an error, never as passed. `max_results` and `limit` raise the
SDK's finding and element bounds; `include_passed` lists passing rule results
too; `root_font_size_px` sets the root font size rem resolves against.
The tool prints at most `show_rows` rows (default 20) and counts the rest.

With no guide loaded or provided, the SDK runs its built-in heuristics
(contrast, select-dark-mode, font-size, touch-target) instead. The tool then
returns the reason, the issues found and the heuristic coverage (which
heuristics could not be fully measured), with NO pass/fail verdict against
any guide. An answer whose findings cannot be read is returned as an error,
never as a clean audit.""",
        inputSchema={
            "type": "object",
            "properties": {
                "guide": {
                    "type": "object",
                    "description": "Inline StyleGuideConfig. Uses the loaded guide if omitted.",
                },
                "element_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only audit these elements. Defaults to all.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Most elements to audit (SDK default applies when "
                        "omitted). Raise it when the answer says the element "
                        "limit cut the selection."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Most findings the SDK lists (SDK default applies when "
                        "omitted). Raise it when the answer says the SDK cut "
                        "the list at maxResults; raise show_rows to see the "
                        "extra rows."
                    ),
                },
                "show_rows": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Most not-passed rows / issues this tool prints (default "
                        "20); the rest are counted, not listed."
                    ),
                },
                "include_passed": {
                    "type": "boolean",
                    "description": (
                        "Style-guide mode: the SDK lists passing rule results "
                        "too (they count toward max_results). Default false."
                    ),
                },
                "root_font_size_px": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "description": (
                        "Style-guide mode: root font size rem resolves against. "
                        "Default: measured from the page."
                    ),
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_design_load_guide",
        description="""Load a style guide for subsequent design audits.

The guide defines design tokens (colors, typography, spacing, etc.) and
validation rules that constrain how elements should be styled.

The guide persists in memory until cleared or replaced.""",
        inputSchema={
            "type": "object",
            "properties": {
                "guide": {
                    "type": "object",
                    "description": "StyleGuideConfig JSON with version, name, tokens, and rules.",
                },
            },
            "required": ["guide"],
        },
    ),
    types.Tool(
        name="sdk_design_review",
        description="""Compound design review: snapshot + state variations + audit + quality evaluation in one call.

Works with both web SDK and React Native SDK apps. On native, state variations
use pressed/focused/disabled instead of hover/focus/active/disabled, responsive
snapshots return only the current device dimensions, and pseudo-elements are empty.

Captures a full design snapshot, optionally captures state variations for
interactive elements, runs the design audit (against the loaded style guide;
with no guide loaded, the SDK's built-in heuristics -- contrast,
select-dark-mode, font-size, touch-target -- reported as issues plus heuristic
coverage, with no pass/fail verdict), and evaluates
per-metric UI quality scores (no aggregate) with actionable recommendations.

This is the primary tool for design review — use it instead of calling
individual design tools separately.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only review these elements. Defaults to all.",
                },
                "include_responsive": {
                    "type": "boolean",
                    "description": "Also capture responsive snapshots at standard breakpoints.",
                    "default": False,
                },
                "include_state_variations": {
                    "type": "boolean",
                    "description": "Capture hover/focus/active/disabled variations for interactive elements.",
                    "default": True,
                },
                "quality_context": {
                    "type": "string",
                    "description": "Quality evaluation context (general, minimal, data-dense, mobile, accessibility, or a custom name from loaded style guide). Defaults to 'general'.",
                },
                "include_quality_evaluation": {
                    "type": "boolean",
                    "description": "Run holistic quality evaluation and include score/findings.",
                    "default": True,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="ui_audit_images",
        description="""Audit every image on the page: loaded, high-enough resolution, undistorted,
layout-safe, described, not oversized or heavy, lazy off-screen, not duplicated.

Discovers the page and evaluates vision-core's image assertions from the facts the
SDK measured. They read no pixels; the route still attempts a capture and reports
any `frameError`, which does not affect them. Returns the runner's outcomes verbatim:
passed, failed, or unknown with a code. An unknown is not a pass, and an image whose
facts could not be read answers unknown on every check.

Per image, a check that does not apply also answers unknown, with a detail saying so:
lcp_image_prioritized on any other image, offscreen_image_lazy on one on screen, a
density check on a vector. So the overall pass stays false in this mode; read each
outcome. Thresholds are yours (the visual system's); one you omit answers unknown for
its assertion.""",
        inputSchema={
            "type": "object",
            "properties": {
                "min_effective": {
                    "type": "number",
                    "description": "Fewest source pixels per device pixel an image may carry.",
                },
                "max_aspect_delta": {
                    "type": "number",
                    "description": "Largest aspect-ratio difference a stretched image may show (0.05 = 5%).",
                },
                "max_effective": {
                    "type": "number",
                    "description": "Most source pixels per device pixel an image may carry.",
                },
                "max_bytes": {
                    "type": "integer",
                    "description": "Largest encoded body size an image may have.",
                },
                "per_image": {
                    "type": "boolean",
                    "description": "One outcome per image and check. False gives one page-wide outcome per check, plus one per image whose facts could not be read.",
                    "default": True,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_design_evaluate",
        description="""Run holistic UI quality evaluation. Returns each enabled metric's 0-100 score,
weight, findings and rawData keys across ux/density/spacing/color/typography/
consistency, plus the top issues with actionable recommendations. There is no
aggregate (no overall, UX or per-category score). These are values, not a
verdict: judge the scores against the standard you are applying.

Contexts adjust what's measured and how strictly:
- general: Balanced evaluation for most web apps
- minimal: Emphasizes whitespace and simplicity
- data-dense: Lenient on density, strict on alignment and consistency
- mobile: Prioritizes touch targets and readability
- accessibility: Focused on WCAG compliance (contrast, heading hierarchy, touch targets)

Use this as the primary tool for assessing overall UI quality.""",
        inputSchema={
            "type": "object",
            "properties": {
                "context": {
                    "type": "string",
                    "enum": [
                        "general",
                        "minimal",
                        "data-dense",
                        "mobile",
                        "accessibility",
                    ],
                    "description": "Evaluation context. Defaults to 'general'.",
                },
                "custom_context": {
                    "type": "object",
                    "description": "Custom context with metric weights/thresholds (overrides context).",
                },
                "element_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only evaluate these elements. Defaults to all.",
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_design_diff",
        description="""Save a UI baseline or diff against a saved baseline for regression detection.

Two modes:
1. save_baseline=true: Save current element state as baseline
2. save_baseline=false (default): Diff current state against saved baseline

Returns added/removed/modified elements and cumulative layout shift score.""",
        inputSchema={
            "type": "object",
            "properties": {
                "save_baseline": {
                    "type": "boolean",
                    "description": "If true, save current state as baseline instead of diffing.",
                    "default": False,
                },
                "label": {
                    "type": "string",
                    "description": "Label for the baseline (only used when save_baseline=true).",
                },
                "element_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only include these elements. Defaults to all.",
                },
            },
            "required": [],
        },
    ),
)


def _relay_payload_error(data: Any, expected: str) -> str | None:
    """The browser relay's failure message, when ``data`` is one, not a payload.

    Some relay design commands answer a failure as a bare ``{error}`` with no
    ``success`` field (``react/commandHandlers.ts`` getElementStyles,
    getElementStateStyles, getResponsiveSnapshots), so it arrives as a success.
    ``expected`` is a key every real payload carries.
    """
    result = as_dict(data)
    error = result.get("error")
    if expected not in result and isinstance(error, str) and error:
        return error
    return None


def _state_style_entries(data: Any) -> list[dict[str, Any]] | None:
    """The per-state style entries, or ``None`` when the response has no list.

    The browser relay answers ``stateStyles`` as a map of placeholders
    (``{hover: 'Requires interaction'}``, ``react/commandHandlers.ts``): it
    cannot compute state styles without real interaction.
    """
    entries = as_dict(data).get("stateStyles")
    if not isinstance(entries, list):
        return None
    return [entry for entry in entries if isinstance(entry, dict)]


# The three verdicts a style-guide audit folds to (SDK ``observation/outcome.ts``
# ``AssertionOutcome``). Only ``passed`` passes.
_STYLE_OUTCOMES = ("passed", "failed", "unknown")


def _style_outcome_counts(report: dict[str, Any]) -> dict[str, Any] | None:
    """``outcomeCounts`` when it carries a number for every outcome, else ``None``."""
    counts = report.get("outcomeCounts")
    if not isinstance(counts, dict):
        return None
    if not all(is_number(counts.get(key)) for key in _STYLE_OUTCOMES):
        return None
    return counts


def _has_pre_outcome_counts(report: dict[str, Any]) -> bool:
    """The report carries the ``passedCount``/``failedCount`` of an SDK before three-state style rules."""
    return "passedCount" in report or "failedCount" in report


def _is_style_audit(data: Any) -> bool:
    """``data`` is a style-guide audit: ``mode: 'style-guide'``, an ``outcome`` and its counts.

    The SDK's style-guide report folds every rule result into ``outcome``
    (``'passed' | 'failed' | 'unknown'``), ``outcomeCounts`` and
    ``unknownCodes`` (``specs/style-types.ts`` ``StyleAuditReport``; plan
    2026-11-07-an-sdk-contract-never-counts-a-skipped-check-as-passed,
    Phase 3). Only that shape is read as a verdict.

    An older SDK's report, with ``passedCount``/``failedCount`` and no
    ``outcome`` (with or without ``mode``), is NOT: that SDK counted a rule
    with no constraints and a value it never read as a pass or a violation,
    so its counts cannot say the guide was met. It is reported as an
    unrecognised shape (UNKNOWN), never as passed. An answer read with
    defaults rendered as a clean "Passed: 0 | Failed: 0" audit (coord finding
    c577a740), and a ``mode`` this server does not know is not a style-guide
    verdict whatever it carries.
    """
    report = as_dict(data)
    counts = _style_outcome_counts(report)
    return (
        report.get("mode") == "style-guide"
        and report.get("outcome") in _STYLE_OUTCOMES
        and counts is not None
        and report.get("outcome") == _style_folded_outcome(counts)
    )


def _style_folded_outcome(counts: dict[str, Any]) -> str:
    """The outcome ``counts`` fold to (SDK ``foldOutcomes``): any failed is failed,
    else any unknown -- or no result at all (``no_results``) -- is unknown, else passed.

    A report whose ``outcome`` disagrees with its own counts contradicts itself and
    is not read as a verdict: a payload saying ``passed`` over failed rows, or over
    no rows, must never render PASSED.
    """
    if counts["failed"]:
        return "failed"
    if counts["unknown"] or not (counts["passed"] or counts["failed"] or counts["unknown"]):
        return "unknown"
    return "passed"


def _style_unknown_codes(report: dict[str, Any]) -> str:
    """``unknownCodes`` as text; a missing or malformed list says so, never ``none``."""
    codes = report.get("unknownCodes")
    if not isinstance(codes, list):
        return "codes not reported"
    named = [str(code) for code in codes]
    return ", ".join(named) if named else "no code reported"


def _style_audit_verdict(report: dict[str, Any]) -> str:
    """The audit's folded verdict and its counts, ``unknown`` said as NOT passed.

    ``report`` is a style-guide audit (``_is_style_audit``). An ``unknown``
    outcome — no result at all (``no_results``), a rule with no constraint or
    an unresolved token (``no_expectation``), a value the element does not
    carry (``input_missing``) — is not a pass, and the line says so with its
    codes.
    """
    counts = _style_outcome_counts(report) or {}
    outcome = report["outcome"]
    tallies = (
        f"Passed: {counts.get('passed')} | Failed: {counts.get('failed')} | "
        f"Unknown: {counts.get('unknown')}"
    )
    if outcome == "passed":
        head = "Outcome: PASSED"
    elif outcome == "failed":
        head = "Outcome: FAILED (not passed)"
    else:
        head = (
            "Outcome: UNKNOWN (not passed: the audit could not decide; "
            f"{_style_unknown_codes(report)})"
        )
    line = f"{head} | {tallies}"
    if outcome != "unknown" and counts.get("unknown"):
        line += f" | Unknown codes: {_style_unknown_codes(report)}"
    return line


def _field_or_unknown(row: dict[str, Any], key: str) -> str:
    """``row[key]`` as text; an absent or null field is ``?``, never ``None``."""
    value = row.get(key)
    return "?" if value is None else str(value)


def _audit_issue_lines(issues: list[Any], limit: int) -> list[str]:
    """``HeuristicDesignAuditIssue`` rows, ``[severity] element: issue (fix)``.

    At most ``limit`` rows, then a count of the rest this tool did not list.
    An entry that is not an object is counted as malformed, never rendered as
    an all-unknown row.
    """
    rows = [raw for raw in issues if isinstance(raw, dict)]
    lines = []
    for issue in rows[:limit]:
        line = (
            f"  [{_field_or_unknown(issue, 'severity')}] "
            f"{_field_or_unknown(issue, 'element')}: "
            f"{_field_or_unknown(issue, 'issue')}"
        )
        if issue.get("fix"):
            line += f" (fix: {issue['fix']})"
        lines.append(line)
    if len(rows) > limit:
        lines.append(
            f"  ... and {len(rows) - limit} more (this tool lists at most {limit})"
        )
    malformed = len(issues) - len(rows)
    if malformed:
        lines.append(f"  {malformed} malformed issue row(s) ignored (not an object)")
    return lines


def _sdk_truncation_note(report: dict[str, Any], sent: int, qualifier: str = "") -> str:
    """What follows "N listed" in a findings header: the SDK's own list bound.

    Both audit modes bound their listed findings by ``maxResults``
    (``resultsTruncated``, ``listableResults``; SDK ``specs/design-request.ts``
    ``AuditResultBounds``). ``sent`` is how many rows the report actually
    carried, malformed ones included (the SDK's ``listableResults`` counts
    every row it lists, so comparing it with the readable rows alone would
    report a disagreement that is only a malformed row). A missing flag is unknown, never "not truncated"; a
    ``listableResults`` that differs from ``sent`` is shown, never hidden, and
    when the list claims not to be truncated that difference is called out as
    the SDK's counts disagreeing. ``qualifier`` follows each "listable" (e.g.
    " incl. passes" when ``includePassed`` makes the SDK count passes too).
    """
    truncated = report.get("resultsTruncated")
    listable = report.get("listableResults")
    differs = is_number(listable) and listable != sent
    if truncated is True:
        return (
            f" of {count_or_unknown(listable)} listable{qualifier}; "
            "the SDK cut the list at "
            f"maxResults={count_or_unknown(report.get('maxResults'))}"
        )
    if truncated is not False:
        of = f" of {listable} listable{qualifier}" if differs else ""
        return f"{of}; whether the SDK truncated the list is unknown"
    if differs:
        return (
            f" of {listable} listable{qualifier}; the SDK's counts disagree: it "
            f"sent {sent} "
            "row(s) and says the list was not truncated"
        )
    return ""


def _audit_unknown_shape(data: Any) -> str:
    """What makes an audit answer neither a style-guide nor a heuristic audit.

    Shared by ``sdk_design_audit`` and ``sdk_design_review`` so both explain
    the same response the same way.
    """
    if not isinstance(data, dict):
        return f"it is not a JSON object ({type(data).__name__})"
    report: dict[str, Any] = data
    mode = report.get("mode")
    if mode is None:
        if _has_pre_outcome_counts(report):
            return (
                "it carries no mode and passedCount/failedCount with no outcome: "
                "an SDK before three-state style rules, whose counts can include "
                "unread values"
            )
        return "it carries no mode and no outcome"
    if mode == "style-guide":
        if "outcome" not in report and _has_pre_outcome_counts(report):
            return (
                "its mode is 'style-guide' but it carries passedCount/failedCount "
                "with no outcome: an SDK before three-state style rules, whose "
                "counts can include unread values"
            )
        return (
            "its mode is 'style-guide' but outcome/outcomeCounts are missing or "
            "malformed"
        )
    return f"its mode {mode!r} is not one this server reads"


def _style_audit_unknown(data: Any) -> str:
    """Why an audit answer is UNKNOWN, keeping any findings it carried.

    Every SDK ``/design/audit`` answer is self-describing by ``mode``
    (``specs/design-request.ts`` ``DesignAuditResponse``): ``style-guide``
    carries ``outcome``/``outcomeCounts``, ``heuristic`` carries ``issues``.
    This is the rest: no ``mode`` (an SDK or transport predating the
    self-describing answer), a ``style-guide`` answer with no readable
    ``outcome`` — including an older SDK's ``passedCount``/``failedCount``,
    which counted unread values — or a ``mode`` this server does not know. Read
    with defaults it would render as a clean "Passed: 0 | Failed: 0" audit
    (coord finding c577a740), so it is reported as UNKNOWN instead. An
    ``issues`` list it carries is still listed: those are findings about the
    page, just not a verdict against the loaded guide.
    """
    shape = _audit_unknown_shape(data)
    report = as_dict(data)
    lines = [
        "Style audit UNKNOWN: the response is neither a style-guide audit nor a "
        f"heuristic audit ({shape}); it says nothing about passing the loaded "
        "guide."
    ]
    issues = report.get("issues")
    if isinstance(issues, list) and issues:
        checked = report.get("checkedElements")
        over = f" over {checked} elements" if is_number(checked) else ""
        readable = sum(1 for raw in issues if isinstance(raw, dict))
        lines.append(f"The response listed {readable} issue(s){over}:")
        lines.extend(_audit_issue_lines(issues, limit=20))
    return "\n".join(lines)


# The heuristics a ``mode: 'heuristic'`` audit runs (SDK ``specs/design-
# request.ts`` ``HeuristicDesignAuditReport``: contrast, dark-mode
# ``<select>``, font size, touch target). Their per-heuristic
# ``heuristicCoverage`` rows are being added by the ui-bridge half of plan
# 2026-11-21-native-design-audit-answers-like-web-design-audit-of (Phase 2).
_AUDIT_HEURISTICS = ("contrast", "select-dark-mode", "font-size", "touch-target")


def _heuristic_coverage_lines(report: dict[str, Any]) -> list[str]:
    """Which heuristics were NOT fully measured, so an empty issue list is read right.

    ``heuristicCoverage`` rows are ``{heuristic, status: 'measured' | 'partial'
    | 'not-applicable', checked, notMeasured, note?}``; the field is being
    added to the SDK's heuristic report by the ui-bridge half of plan
    2026-11-21-native-design-audit-answers-like-web-design-audit-of (Phase 2).
    A row is fully measured only when its status is ``measured`` AND its
    ``notMeasured`` is the number 0; every other row is listed. A row whose
    ``heuristic`` is not a string is listed under its raw value and never
    counts as measuring anything; an entry that is not an object is counted as
    malformed and ignored, never silently dropped. A report
    without the field (an SDK predating it), with a malformed one, or without a
    row for a heuristic says nothing about that heuristic: it is reported as
    not reported or unknown, never as measured.
    """
    if "heuristicCoverage" not in report:
        return [
            "Heuristic coverage: NOT REPORTED (this SDK predates heuristicCoverage); "
            "whether every heuristic was measured is unknown, so an empty issue "
            "list does not show a clean page."
        ]
    coverage = report["heuristicCoverage"]
    if not isinstance(coverage, list):
        return [
            "Heuristic coverage: UNKNOWN (heuristicCoverage was malformed: "
            f"{type(coverage).__name__}, not a list); whether every heuristic was "
            "measured is unknown, so an empty issue list does not show a clean page."
        ]
    rows = [row for row in coverage if isinstance(row, dict)]
    malformed = len(coverage) - len(rows)
    lines = []
    reported: set[str] = set()
    for row in rows:
        heuristic = row.get("heuristic")
        if isinstance(heuristic, str):
            reported.add(heuristic)
            name = heuristic
        else:
            # Never a measured heuristic: listed under its raw value.
            name = f"? (heuristic={heuristic!r})"
        status = row.get("status")
        not_measured = row.get("notMeasured")
        if (
            isinstance(heuristic, str)
            and status == "measured"
            and is_number(not_measured)
            and not_measured == 0
        ):
            continue
        line = (
            f"  {name}: {status if status is not None else 'unknown'} "
            f"(checked {count_or_unknown(row.get('checked'))}, not measured "
            f"{count_or_unknown(not_measured)})"
        )
        if row.get("note"):
            line += f" - {row['note']}"
        lines.append(line)
    absent = [name for name in _AUDIT_HEURISTICS if name not in reported]
    if absent:
        lines.append(f"  no coverage row for: {', '.join(absent)} (coverage unknown)")
    if malformed:
        lines.append(f"  {malformed} malformed coverage row(s) ignored (not an object)")
    unrecognised = sorted(reported - set(_AUDIT_HEURISTICS))
    extra = (
        [
            f"  unrecognised heuristic(s): {', '.join(unrecognised)} (not one of "
            "the heuristics this server knows; not counted)"
        ]
        if unrecognised
        else []
    )
    if not lines:
        known = len(reported & set(_AUDIT_HEURISTICS))
        return [f"Heuristic coverage: all {known} heuristics measured", *extra]
    return ["Heuristic coverage (heuristics not fully measured):", *lines, *extra]


def _heuristic_audit_lines(report: dict[str, Any], limit: int) -> list[str]:
    """A ``mode: 'heuristic'`` ``/design/audit`` answer: no style guide was used.

    ``reason`` says why the heuristics ran; ``issues`` is bounded by the SDK's
    ``maxResults`` (``resultsTruncated``, ``listableResults``) and then by
    ``limit`` here; ``heuristicCoverage`` says which heuristics could not be
    fully measured (SDK ``specs/design-request.ts``
    ``HeuristicDesignAuditReport``; the coverage field is being added by the
    ui-bridge half of plan
    2026-11-21-native-design-audit-answers-like-web-design-audit-of, Phase 2).
    A missing ``issues`` list is UNKNOWN, not a clean page, and "N listed"
    counts only the issue rows that are objects. The header names
    the heuristics this server knows of; which of them the SDK actually
    measured is the coverage section's to say.
    """
    reason = report.get("reason")
    lines = [
        "Heuristic design audit (no style guide; the built-in heuristics this "
        f"server knows: {', '.join(_AUDIT_HEURISTICS)})",
        f"Reason: {reason if isinstance(reason, str) and reason else 'not reported'}",
        _audit_selection(report),
    ]
    issues = report.get("issues")
    if not isinstance(issues, list):
        lines.append("Issues: UNKNOWN (the report carried no issues list)")
    else:
        rows = [raw for raw in issues if isinstance(raw, dict)]
        header = (
            f"Issues ({len(rows)} listed{_sdk_truncation_note(report, len(issues))}"
        )
        header += "):" if issues else ")"
        lines.append(header)
        lines.extend(_audit_issue_lines(issues, limit=limit))
    lines.extend(_heuristic_coverage_lines(report))
    return lines


def _audit_selection(report: dict[str, Any]) -> str:
    """How many elements the audit checked, out of how many it selected.

    In style-guide mode ``totalElements`` is the SELECTION (registered elements
    with a live node), not the checked count: the SDK's element ``limit`` can
    cut it (``truncated``), and ``checkedElements`` is what was audited (SDK
    ``specs/design-request.ts`` ``DesignSelectionReport``, ``designAuditOf``).
    """
    line = (
        f"Elements: checked {count_or_unknown(report.get('checkedElements'))} of "
        f"{count_or_unknown(report.get('totalElements'))} selected"
    )
    truncated = report.get("truncated")
    if truncated is True:
        line += (
            f" (the SDK's element limit={count_or_unknown(report.get('limit'))} "
            "cut the selection; the rest were NOT audited)"
        )
    elif truncated is not False:
        line += " (whether the element limit cut the selection is unknown)"
    missing = report.get("missingElementCount")
    if is_number(missing) and missing > 0:
        line += f"; {missing} requested ids not registered"
    unreadable = report.get("unreadableElementCount")
    if is_number(unreadable) and unreadable > 0:
        line += (
            f"; {unreadable} registered elements had no HTMLElement node (not "
            f"counted in the {count_or_unknown(report.get('totalElements'))} "
            "selected)"
        )
    return line


def _verdict_tag(item: dict[str, Any]) -> str:
    """`` UNKNOWN (code)`` for an ``unknown`` row or constraint, ``""`` otherwise.

    A row whose ``outcome`` is absent or not one of the three is not passed
    either, and says so rather than reading as a failure it was never shown
    to be.
    """
    outcome = item.get("outcome")
    if outcome == "unknown":
        return f" UNKNOWN ({item.get('code') or 'no code reported'})"
    if outcome not in _STYLE_OUTCOMES:
        return f" outcome {outcome!r} not readable"
    return ""


def _style_audit_findings(report: dict[str, Any], limit: int) -> list[str]:
    """The severity counts and not-passed rows of a style-guide ``/design/audit``.

    ``summary.errors`` / ``summary.warnings`` / ``summary.info`` are COUNTS of
    the results that did not pass, ``failed`` and ``unknown`` alike (SDK
    ``specs/design-audit-core.ts`` ``StyleGuideDesignAuditReport``); those
    rows live in ``results[]`` only (an entry that is not an object is
    counted as malformed, never dropped), bounded by the SDK's ``maxResults``
    (``resultsTruncated``, ``listableResults``). A row or constraint whose
    ``outcome`` is not ``passed`` is listed, an ``unknown`` one tagged with its
    code. A missing ``summary`` or count renders ``unknown``, never zero; a
    missing ``results`` list is UNKNOWN, not a clean audit.
    """
    summary = report.get("summary")
    if isinstance(summary, dict):
        counts = (
            f"errors={count_or_unknown(summary.get('errors'))} "
            f"warnings={count_or_unknown(summary.get('warnings'))} "
            f"info={count_or_unknown(summary.get('info'))}"
        )
    else:
        counts = "unknown (the report carried no summary)"
    lines = [f"Not passed by severity: {counts}"]

    results = report.get("results")
    if not isinstance(results, list):
        lines.append("Rows not passed: UNKNOWN (the report carried no results list)")
        return lines
    rows = [row for row in results if isinstance(row, dict)]
    not_passed = [row for row in rows if row.get("outcome") != "passed"]
    if report.get("includePassed") is True:
        # listableResults (and maxResults) count passes too: the bound is
        # stated in rows, never set against the not-passed count alone.
        lines.append(
            f"Rows not passed ({len(not_passed)} not passed; {len(results)} rows "
            f"sent incl. passes"
            f"{_sdk_truncation_note(report, len(results), ' incl. passes')}):"
        )
    else:
        lines.append(
            f"Rows not passed ({len(not_passed)} listed"
            f"{_sdk_truncation_note(report, len(results))}):"
        )
    for row in not_passed[:limit]:
        eid = row.get("elementId", "?")
        rule_id = row.get("ruleId", "?")
        severity = row.get("severity", "?")
        constraints = row.get("constraintResults")
        open_constraints = [
            cr
            for cr in (constraints if isinstance(constraints, list) else [])
            if isinstance(cr, dict) and cr.get("outcome") != "passed"
        ]
        if not open_constraints:
            lines.append(f"  [{eid}] {rule_id} ({severity}){_verdict_tag(row)}")
        for cr in open_constraints:
            detail = cr.get("message") or cr.get("unknownDetail") or "?"
            lines.append(
                f"  [{eid}] {rule_id} ({severity}){_verdict_tag(cr)}: {detail}"
                f" (actual {cr.get('actualValue', '?')}, expected "
                f"{cr.get('expectedValue', '?')})"
            )
    if len(not_passed) > limit:
        lines.append(f"  ... and {len(not_passed) - limit} more rows not shown here")
    malformed = len(results) - len(rows)
    if malformed:
        lines.append(f"  {malformed} malformed row(s) ignored (not an object)")
    return lines


def _responsive_payload(data: Any) -> dict[str, Any] | None:
    """The SDK's ``ResponsiveSnapshotsResponse``, or ``None`` for any other shape.

    The SDK answers ``{snapshots: [...], method, mediaQueriesReevaluated, ...}``
    (``specs/design-request.ts``). An unrecognised shape is an error, never one
    empty viewport.
    """
    payload = as_dict(data)
    if isinstance(payload.get("snapshots"), list):
        return payload
    inner = as_dict(payload.get("data"))
    if isinstance(inner.get("snapshots"), list):
        return inner
    return None


def _responsive_unrecognised(data: Any) -> str:
    """Why a responsive answer could not be read, naming what arrived."""
    if isinstance(data, dict):
        shape = f"an object with keys {sorted(data.keys())}"
    else:
        shape = type(data).__name__
    return (
        "the responsive answer is not a {snapshots: [...]} payload "
        f"(got {shape}); its viewports are UNKNOWN"
    )


def _responsive_header(payload: dict[str, Any]) -> list[str]:
    """How the snapshots were taken: the method and its honesty fields."""
    snapshots = payload["snapshots"]
    mqr = payload.get("mediaQueriesReevaluated")
    lines = [
        f"Responsive snapshots ({len(snapshots)} of "
        f"{count_or_unknown(payload.get('requestedViewports'))} requested viewports):",
        f"  method={payload.get('method', 'unknown')} "
        f"mediaQueriesReevaluated={mqr if isinstance(mqr, bool) else 'unknown'} "
        f"windowInnerWidth={count_or_unknown(payload.get('windowInnerWidth'))}",
    ]
    if mqr is False:
        lines.append(
            "  NOTE: @media queries were NOT re-evaluated; each width is a "
            "root-width constraint, not a real narrow viewport."
        )
    for field in ("timedOut", "framesSkipped"):
        value = payload.get(field)
        lines.append(f"  {field}={value if isinstance(value, bool) else 'unknown'}")
    return lines


def _quality_metric_lines(report: dict[str, Any], issue_limit: int) -> list[str]:
    """Each enabled metric's own values, then ``topIssues``.

    No aggregate: no overall or UX score and no per-category average, whether
    or not the producer sends one. A score is judged by the caller.
    """
    lines: list[str] = []
    metrics = report.get("metrics")
    if not isinstance(metrics, list):
        lines.append("Metrics: UNKNOWN (the report carried no metrics list)")
    else:
        enabled = [m for m in metrics if isinstance(m, dict) and m.get("enabled")]
        lines.append(f"Metrics ({len(enabled)} enabled of {len(metrics)}):")
        for m in enabled:
            label = m.get("label") or m.get("metricId", "?")
            score = m.get("score")
            weight = m.get("weight")
            findings = m.get("findings")
            raw = m.get("rawData")
            finding_count = (
                str(len(findings)) if isinstance(findings, list) else "unknown"
            )
            lines.append(
                f"  {label} [{m.get('category', '?')}]: "
                f"score={score if is_number(score) else 'unknown'} "
                f"weight={weight if is_number(weight) else 'unknown'} "
                f"findings={finding_count}"
            )
            if isinstance(raw, dict) and raw:
                lines.append(f"    rawData keys: {', '.join(sorted(raw.keys()))}")
            for finding in (findings if isinstance(findings, list) else [])[:3]:
                f = as_dict(finding)
                lines.append(
                    f"    [{str(f.get('severity', 'info')).upper()}] "
                    f"{f.get('message', '?')}"
                )
            if isinstance(findings, list) and len(findings) > 3:
                lines.append(f"    ... and {len(findings) - 3} more findings")

    top_issues = report.get("topIssues")
    if not isinstance(top_issues, list):
        lines.append("Top issues: UNKNOWN (the report carried no topIssues list)")
    elif top_issues:
        lines.append(f"Top issues ({len(top_issues)}):")
        for raw_issue in top_issues[:issue_limit]:
            issue = as_dict(raw_issue)
            lines.append(
                f"  [{str(issue.get('severity', 'info')).upper()}] "
                f"{issue.get('message', '?')}"
            )
            rec = issue.get("recommendation")
            if rec:
                lines.append(f"    → {rec}")
    else:
        lines.append("Top issues: none")
    return lines


async def _sdk_design_styles(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = arguments.get("element_id", "")
    include_state_variations = arguments.get("include_state_variations", False)

    if element_id:
        # Resolve ref if needed
        element_id = runtime.ref_manager.resolve(element_id)
        response = await ui_client.sdk_design_element_styles(element_id)
        if not response.success:
            return tool_error(f"Error: {response.describe_error()}")
        data = response.data or {}
        relay_error = _relay_payload_error(data, "styles")
        if relay_error is not None:
            return tool_error(f"Error: {relay_error}")
        result_lines = [f"Design styles for {element_id}:"]
        styles = data.get("styles", {})
        for prop, val in styles.items():
            if val and val != "none" and val != "normal" and val != "0px":
                result_lines.append(f"  {prop}: {val}")

        custom_props = data.get("customProperties", {})
        if custom_props:
            result_lines.append("\n  Custom Properties:")
            for prop, val in sorted(custom_props.items()):
                result_lines.append(f"    {prop}: {val}")

        if include_state_variations:
            sv_resp = await ui_client.sdk_design_state_styles(element_id)
            if sv_resp.success:
                sv_entries = _state_style_entries(sv_resp.data)
                if sv_entries is None:
                    result_lines.append(
                        "\n  State variations: UNKNOWN (the response "
                        "carried no per-state styles)"
                    )
                for state_info in sv_entries or []:
                    state_name = state_info.get("state", "?")
                    diffs = state_info.get("diffFromDefault", [])
                    if diffs:
                        result_lines.append(f"\n  [{state_name}] changes:")
                        for d in diffs:
                            result_lines.append(
                                f"    {d['property']}: {d['defaultValue']} → {d['stateValue']}"
                            )

        return [types.TextContent(type="text", text="\n".join(result_lines))]
    else:
        # Get snapshot of all elements
        response = await ui_client.sdk_design_snapshot()
        if not response.success:
            return tool_error(f"Error: {response.describe_error()}")
        data = response.data or {}
        elements = data.get("elements", [])
        result_lines = [f"Design snapshot ({len(elements)} elements):"]
        for el in elements[:50]:  # Limit output
            eid = el.get("elementId", "?")
            etype = el.get("type", "?")
            styles = el.get("styles", {})
            font_size = styles.get("fontSize", "?")
            color = styles.get("color", "?")
            bg = styles.get("backgroundColor", "?")
            custom_count = len(el.get("customProperties", {}))
            cp_str = f" vars={custom_count}" if custom_count else ""
            result_lines.append(
                f"  {eid} ({etype}): font={font_size} color={color} bg={bg}{cp_str}"
            )
        if len(elements) > 50:
            result_lines.append(f"  ... and {len(elements) - 50} more")
        return [types.TextContent(type="text", text="\n".join(result_lines))]


async def _sdk_design_state_styles(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_id = runtime.ref_manager.resolve(arguments["element_id"])
    states = arguments.get("states")
    response = await ui_client.sdk_design_state_styles(element_id, states)
    if not response.success:
        return error_result(response)
    relay_error = _relay_payload_error(response.data, "stateStyles")
    if relay_error is not None:
        return tool_error(f"Error: {relay_error}")
    entries = _state_style_entries(response.data)
    if entries is None:
        return tool_error(
            f"State styles for {element_id} UNKNOWN: the response carried no "
            "per-state list; this transport cannot compute state styles."
        )
    result_lines = [f"State styles for {element_id}:"]
    for state_info in entries:
        state_name = state_info.get("state", "?")
        diffs = state_info.get("diffFromDefault", [])
        if state_name == "default":
            result_lines.append("\n  [default] (base styles)")
        elif diffs:
            result_lines.append(f"\n  [{state_name}] ({len(diffs)} changes):")
            for d in diffs:
                result_lines.append(
                    f"    {d['property']}: {d['defaultValue']} → {d['stateValue']}"
                )
        else:
            result_lines.append(f"\n  [{state_name}] no changes")
    return [types.TextContent(type="text", text="\n".join(result_lines))]


async def _sdk_design_responsive(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    viewports = arguments.get("viewports")
    element_ids = arguments.get("element_ids")
    response = await ui_client.sdk_design_responsive(viewports, element_ids)
    if not response.success:
        return error_result(response)
    relay_error = _relay_payload_error(response.data, "snapshots")
    if relay_error is not None:
        return tool_error(f"Error: {relay_error}")
    payload = _responsive_payload(response.data)
    if payload is None:
        return tool_error(f"Error: {_responsive_unrecognised(response.data)}")
    result_lines = _responsive_header(payload)
    for raw_snap in payload["snapshots"]:
        snap = as_dict(raw_snap)
        vw = snap.get("viewportWidth", "?")
        label = snap.get("viewportLabel", "")
        raw_elems = snap.get("elements")
        if not isinstance(raw_elems, list):
            result_lines.append(
                f"\n  === {label} ({vw}px) — elements UNKNOWN (no list) ==="
            )
            continue
        vp_elements: list[Any] = raw_elems
        result_lines.append(
            f"\n  === {label} ({vw}px) — {len(vp_elements)} elements ==="
        )
        for el in vp_elements[:20]:
            eid = el.get("elementId", "?") if isinstance(el, dict) else "?"
            rect = el.get("rect", {}) if isinstance(el, dict) else {}
            w = rect.get("width", "?") if isinstance(rect, dict) else "?"
            h = rect.get("height", "?") if isinstance(rect, dict) else "?"
            display = (
                el.get("styles", {}).get("display", "?")
                if isinstance(el, dict)
                else "?"
            )
            custom_count = (
                len(el.get("customProperties", {})) if isinstance(el, dict) else 0
            )
            cp_str = f" vars={custom_count}" if custom_count else ""
            result_lines.append(f"    {eid}: {w}×{h} display={display}{cp_str}")
        if len(vp_elements) > 20:
            result_lines.append(f"    ... and {len(vp_elements) - 20} more")
    return [types.TextContent(type="text", text="\n".join(result_lines))]


async def _sdk_design_audit(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    guide = arguments.get("guide")
    element_ids = arguments.get("element_ids")
    response = await ui_client.sdk_design_audit(
        guide,
        element_ids,
        limit=arguments.get("limit"),
        max_results=arguments.get("max_results"),
        include_passed=arguments.get("include_passed"),
        root_font_size_px=arguments.get("root_font_size_px"),
    )
    requested_rows = arguments.get("show_rows")
    show_rows = 20
    rows_note: list[str] = []
    if isinstance(requested_rows, float) and requested_rows.is_integer():
        requested_rows = int(requested_rows)
    if (
        isinstance(requested_rows, int)
        and not isinstance(requested_rows, bool)
        and requested_rows >= 1
    ):
        show_rows = requested_rows
    elif requested_rows is not None:
        # Said, never silently replaced: the caller asked for a number
        # of rows this tool cannot honour.
        rows_note = [
            f"show_rows={requested_rows!r} is not an integer >= 1; "
            "listing at most the default 20 rows"
        ]
    if not response.success:
        return error_result(response)
    report = as_dict(response.data)
    if report.get("mode") == "heuristic":
        heuristic_text = "\n".join(
            [*_heuristic_audit_lines(report, limit=show_rows), *rows_note]
        )
        if guide is not None:
            # The caller's guide was not applied: the heuristic
            # findings are no answer to the audit that was asked for.
            return tool_error(
                "Style audit did not run: a guide was provided but the SDK "
                f"ran heuristics; the guide audit did not run.\n{heuristic_text}"
            )
        issues = report.get("issues")
        if not isinstance(issues, list) or (
            issues and not any(isinstance(raw, dict) for raw in issues)
        ):
            # Its findings are UNKNOWN (no list, or no readable row):
            # flagged like every other unreadable audit, with the
            # reason and selection kept.
            return tool_error(heuristic_text)
        return [types.TextContent(type="text", text=heuristic_text)]
    if not _is_style_audit(report):
        return tool_error(_style_audit_unknown(response.data))
    style_text = "\n".join(
        [
            f"Style Audit: {report.get('guideName', '?')}",
            _audit_selection(report),
            f"Rules: {count_or_unknown(report.get('totalRules'))}",
            _style_audit_verdict(report),
            *_style_audit_findings(report, limit=show_rows),
            *rows_note,
        ]
    )
    results = report.get("results")
    if not isinstance(results, list) or (
        results and not any(isinstance(row, dict) for row in results)
    ):
        # Its not-passed rows are UNKNOWN (no list, or no readable row):
        # flagged like the heuristic report with no issues list, with
        # the counts kept.
        return tool_error(style_text)
    return [types.TextContent(type="text", text=style_text)]


async def _sdk_design_load_guide(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    guide = arguments["guide"]
    response = await ui_client.sdk_design_load_guide(guide)
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=f"Style guide loaded: {guide.get('name', '?')} ({len(guide.get('rules', []))} rules)",
        )
    ]


async def _sdk_design_review(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    element_ids = arguments.get("element_ids")
    include_responsive = arguments.get("include_responsive", False)
    include_state_variations = arguments.get("include_state_variations", True)
    quality_context = arguments.get("quality_context", "general")
    include_quality_evaluation = arguments.get("include_quality_evaluation", True)
    result_lines = ["=== Design Review ==="]

    # 1. Get design snapshot
    snap_resp = await ui_client.sdk_design_snapshot(element_ids)
    if not snap_resp.success:
        return tool_error(
            f"Error getting design snapshot: {snap_resp.describe_error()}"
        )
    snap_data = snap_resp.data or {}
    elements = snap_data.get("elements", [])
    result_lines.append(f"\nSnapshot: {len(elements)} elements")
    for el in elements[:30]:
        eid = el.get("elementId", "?")
        etype = el.get("type", "?")
        styles = el.get("styles", {})
        custom_count = len(el.get("customProperties", {}))
        cp_str = f" vars={custom_count}" if custom_count else ""
        result_lines.append(
            f"  {eid} ({etype}): font={styles.get('fontSize', '?')} "
            f"color={styles.get('color', '?')} bg={styles.get('backgroundColor', '?')}{cp_str}"
        )
    if len(elements) > 30:
        result_lines.append(f"  ... and {len(elements) - 30} more")

    # 2. State variations for interactive elements
    if include_state_variations:
        interactive_ids = [
            el.get("elementId")
            for el in elements
            if el.get("type")
            in (
                "button",
                "input",
                "select",
                "link",
                "checkbox",
                "radio",
                "textarea",
                "pressable",
                "touchable",
                "switch",
            )
        ]
        if interactive_ids:
            result_lines.append(
                f"\nState variations ({len(interactive_ids)} interactive elements):"
            )
            for eid in interactive_ids[:10]:
                sv_resp = await ui_client.sdk_design_state_styles(eid)
                if sv_resp.success:
                    sv_entries = _state_style_entries(sv_resp.data)
                    if sv_entries is None:
                        result_lines.append(
                            f"  {eid}: UNKNOWN (the response carried no "
                            "per-state styles)"
                        )
                    for state_info in sv_entries or []:
                        diffs = state_info.get("diffFromDefault", [])
                        if diffs:
                            state_name = state_info.get("state", "?")
                            result_lines.append(
                                f"  {eid} [{state_name}]: {len(diffs)} changes"
                            )
                            for d in diffs[:5]:
                                result_lines.append(
                                    f"    {d['property']}: {d['defaultValue']} → {d['stateValue']}"
                                )
                            if len(diffs) > 5:
                                result_lines.append(
                                    f"    ... and {len(diffs) - 5} more"
                                )

    # 3. Responsive snapshots
    if include_responsive:
        resp_resp = await ui_client.sdk_design_responsive(element_ids=element_ids)
        resp_error: str | None
        if resp_resp.success:
            resp_error = _relay_payload_error(resp_resp.data, "snapshots")
            resp_payload = _responsive_payload(resp_resp.data)
        else:
            # A responsive capture that did not run is reported, not
            # dropped from the review.
            resp_error = resp_resp.describe_error()
            resp_payload = None
        if resp_error is not None:
            result_lines.append(f"\nResponsive: UNKNOWN ({resp_error})")
        elif resp_payload is None:
            result_lines.append(
                f"\nResponsive: UNKNOWN ({_responsive_unrecognised(resp_resp.data)})"
            )
        else:
            result_lines.append("")
            result_lines.extend(_responsive_header(resp_payload))
            for raw_snap in resp_payload["snapshots"]:
                snap = as_dict(raw_snap)
                label = snap.get("viewportLabel", "?")
                vw = snap.get("viewportWidth", "?")
                elems = snap.get("elements")
                count = str(len(elems)) if isinstance(elems, list) else "unknown"
                result_lines.append(f"  {label} ({vw}px): {count} elements")

    # 4. Style audit (if guide loaded)
    audit_resp = await ui_client.sdk_design_audit(element_ids=element_ids)
    audit_report = as_dict(audit_resp.data)
    if audit_resp.success and audit_report.get("mode") == "heuristic":
        # No guide was loaded: the SDK ran its built-in heuristics,
        # which are findings about the page, not a guide verdict.
        heuristic = _heuristic_audit_lines(audit_report, limit=10)
        result_lines.append(f"\n{heuristic[0]}")
        result_lines.extend(f"  {line}" for line in heuristic[1:])
    elif audit_resp.success and not _is_style_audit(audit_report):
        listed = audit_report.get("issues")
        found = ""
        if isinstance(listed, list):
            readable_issues = sum(1 for raw in listed if isinstance(raw, dict))
            found = f"; it listed {readable_issues} issue(s)"
            if len(listed) > readable_issues:
                found += (
                    f"; {len(listed) - readable_issues} malformed issue row(s) "
                    "ignored (not an object)"
                )
        result_lines.append(
            "\nStyle audit: UNKNOWN (the response is neither a style-guide "
            f"audit nor a heuristic audit: {_audit_unknown_shape(audit_resp.data)}"
            f"{found})"
        )
    elif audit_resp.success:
        report = as_dict(audit_resp.data)
        result_lines.append(f"\nStyle audit: {_style_audit_verdict(report)}")
        result_lines.append(f"  {_audit_selection(report)}")
        result_lines.extend(
            f"  {line}" for line in _style_audit_findings(report, limit=10)
        )
    else:
        # Every audit failure is reported, including "no style guide":
        # an audit that did not run is not a clean audit.
        result_lines.append(f"\nStyle audit: {audit_resp.describe_error()}")

    # 5. Quality evaluation
    if include_quality_evaluation:
        try:
            eval_resp = await ui_client.sdk_design_evaluate(
                context=quality_context,
                element_ids=element_ids,
            )
            if eval_resp.success:
                report = as_dict(eval_resp.data)
                result_lines.append(
                    f"\nQuality evaluation ({report.get('contextName', '?')}):"
                )
                result_lines.extend(
                    f"  {line}" for line in _quality_metric_lines(report, issue_limit=5)
                )
            else:
                result_lines.append(
                    f"\nQuality evaluation: {eval_resp.describe_error()}"
                )
        except Exception as e:
            result_lines.append(f"\nQuality evaluation error: {e}")

    return [types.TextContent(type="text", text="\n".join(result_lines))]


async def _ui_audit_images(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    discovered = await ui_client.discover_media()
    if not discovered.success:
        return error_result(discovered)
    snapshot = project_audit_snapshot(discovered.data)
    response = await ui_client.vision_assert(
        snapshot,
        image_assertions(
            [row["id"] for row in snapshot["elements"]],
            arguments,
            per_image=arguments.get("per_image", True),
            unread=unread_image_ids(discovered.data),
        ),
    )
    if not response.success:
        return error_result(response)
    return [types.TextContent(type="text", text=json.dumps(response.data, indent=2))]


async def _sdk_design_evaluate(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    context = arguments.get("context")
    custom_context = arguments.get("custom_context")
    element_ids = arguments.get("element_ids")

    response = await ui_client.sdk_design_evaluate(
        context=context,
        custom_context=custom_context,
        element_ids=element_ids,
    )

    if not response.success:
        return tool_error(f"Quality evaluation error: {response.describe_error()}")

    report = as_dict(response.data)
    lines = [
        f"=== UI Quality Evaluation ({report.get('contextName', '?')}) ===",
        f"Elements: {count_or_unknown(report.get('totalElements'))}  "
        f"Duration: {count_or_unknown(report.get('durationMs'))}ms",
        "",
        *_quality_metric_lines(report, issue_limit=10),
    ]
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _sdk_design_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    save_baseline = arguments.get("save_baseline", False)
    label = arguments.get("label")
    element_ids = arguments.get("element_ids")

    if save_baseline:
        response = await ui_client.sdk_design_save_baseline(
            label=label, element_ids=element_ids
        )
        if not response.success:
            return tool_error(f"Save baseline error: {response.describe_error()}")
        data = response.data or {}
        return [
            types.TextContent(
                type="text",
                text=f"Baseline saved: {data.get('elementCount', '?')} elements"
                + (f" (label: {label})" if label else ""),
            )
        ]
    else:
        response = await ui_client.sdk_design_diff_baseline(element_ids=element_ids)
        if not response.success:
            return tool_error(f"Diff baseline error: {response.describe_error()}")

        # ui-bridge specs/quality-types.ts SnapshotDiffReport: the SDK
        # server always sends the three lists, the CLS and the boolean
        # verdict. The browser relay's diffBaseline (react/
        # commandHandlers.ts) sends only element counts, so each field
        # it omits is UNKNOWN rather than a zero or a "No".
        diff_report = as_dict(response.data)
        added = as_list(diff_report.get("added"))
        removed = as_list(diff_report.get("removed"))
        modified = as_list(diff_report.get("modified"))
        cls = diff_report.get("cumulativeLayoutShift")
        significant = diff_report.get("hasSignificantChanges")

        lines = ["=== Snapshot Diff ==="]
        lines.append(
            f"Changes: {_change_count(diff_report, 'added')} added, "
            f"{_change_count(diff_report, 'removed')} removed, "
            f"{_change_count(diff_report, 'modified')} modified"
        )
        lines.append(f"Cumulative Layout Shift: {cls if is_number(cls) else 'UNKNOWN'}")
        if isinstance(significant, bool):
            lines.append(f"Significant Changes: {'Yes' if significant else 'No'}")
        else:
            lines.append(
                "Significant Changes: UNKNOWN (the response carried no "
                f"boolean 'hasSignificantChanges', got {significant!r})"
            )
        if "baselineElements" in diff_report and "added" not in diff_report:
            lines.append(
                "Elements: "
                f"{diff_report.get('baselineElements')} in the baseline, "
                f"{diff_report.get('currentElements')} now. This "
                "transport (the browser relay) sends counts only, not a "
                "diff."
            )

        if added:
            lines.append(f"\nAdded ({len(added)}):")
            for d in added[:10]:
                lines.append(f"  + {d.get('elementId', '?')}")
            if len(added) > 10:
                lines.append(f"  ... and {len(added) - 10} more")

        if removed:
            lines.append(f"\nRemoved ({len(removed)}):")
            for d in removed[:10]:
                lines.append(f"  - {d.get('elementId', '?')}")
            if len(removed) > 10:
                lines.append(f"  ... and {len(removed) - 10} more")

        if modified:
            lines.append(f"\nModified ({len(modified)}):")
            for d in modified[:15]:
                eid = d.get("elementId", "?")
                style_changes = d.get("styleChanges", [])
                layout_shift = d.get("layoutShift")
                parts = []
                if style_changes:
                    parts.append(f"{len(style_changes)} style changes")
                if layout_shift:
                    parts.append(
                        f"layout: dx={layout_shift.get('dx', 0):.0f} "
                        f"dy={layout_shift.get('dy', 0):.0f}"
                    )
                lines.append(f"  ~ {eid}: {', '.join(parts) if parts else 'modified'}")
                if style_changes:
                    for sc in style_changes[:5]:
                        lines.append(
                            f"      {sc.get('property', '?')}: "
                            f"{sc.get('oldValue', '')} \u2192 {sc.get('newValue', '')}"
                        )
                    if len(style_changes) > 5:
                        lines.append(f"      ... and {len(style_changes) - 5} more")
            if len(modified) > 15:
                lines.append(f"  ... and {len(modified) - 15} more")

        diff_text = "\n".join(lines)
        if not isinstance(significant, bool):
            return tool_error(
                f"Snapshot diff verdict UNKNOWN: whether the changes are "
                f"significant is not known. This is not 'No'.\n{diff_text}"
            )
        return [types.TextContent(type="text", text=diff_text)]


FAMILY = Family(
    "design",
    tools=TOOLS,
    handlers={
        "sdk_design_styles": _sdk_design_styles,
        "sdk_design_state_styles": _sdk_design_state_styles,
        "sdk_design_responsive": _sdk_design_responsive,
        "sdk_design_audit": _sdk_design_audit,
        "sdk_design_load_guide": _sdk_design_load_guide,
        "sdk_design_review": _sdk_design_review,
        "ui_audit_images": _ui_audit_images,
        "sdk_design_evaluate": _sdk_design_evaluate,
        "sdk_design_diff": _sdk_design_diff,
    },
)
