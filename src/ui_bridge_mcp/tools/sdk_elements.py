"""The SDK element family: listing, inspecting and acting on an SDK app's elements.

``sdk_elements``, ``sdk_discover`` and ``sdk_get_element`` read the connected
SDK app's registered elements; the per-verb tools (``sdk_click`` …
``sdk_reset``) act on one element; ``sdk_component_action`` and
``sdk_element_action`` run a named action, and ``sdk_control_batch`` runs a
list of steps in one request. The pointer verbs take their position, click
count and hold duration through ``element_action_params``.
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
from ..client import FIELD_LIMIT, UIBridgeClient, UIBridgeResponse, _finite_ms
from ..element_action_params import (
    DRAG_POINT_PROPERTIES,
    describe_sent,
    drag_point_params,
    pointer_params,
    pointer_properties,
)
from ..elements import element_state, is_content_element, stated_content_role
from ..render import _CUT_ESCAPE, SHORT_FIELD_LIMIT, _shown, _visible
from ..results import (
    ToolResult,
    as_dict,
    as_list,
    count_or_unknown,
    error_result,
    is_number,
    text,
    tool_error,
)
from .family import Family

# =============================================================================
# Failures that arrive inside a success envelope
# =============================================================================
#
# Some producers answer a failure with ``success: true``: the request worked,
# but what it asked for did not happen. Each helper below reads the producer's
# own verdict field and flags the failure. A verdict field that is absent or not
# a boolean is UNKNOWN, and UNKNOWN is never reported as a success.


# The most characters of one batch step's own answer that a report quotes. A
# step's answer is an action's full response (or a whole snapshot) and a batch
# holds many of them; a cut is marked with the answer's real length.
BATCH_STEP_DATA_LIMIT = 1000
# The most characters of ONE action's own ``result`` that a reply quotes
# (sdk_component_action, sdk_element_action). About a thousand tokens of JSON:
# several times what the readings a scene action returns take (a camera, a pick,
# a hash and a flag), and well under what an unbounded result (every sample of
# a capture, a whole scene graph) would put in front of the caller. It is four
# times the batch step's bound because here the result is the whole answer the
# caller asked for, where a batch quotes a handful of them side by side.
RESULT_LIMIT = 4000
# How much of an app-supplied scalar a report shows. A step's label, type, index,
# code and error, an effect verification's outcome, cause and coverage, a count
# and a duration all arrive from the app, so each is bounded and set on ONE line:
# a report's lines are its steps, and a value carrying a newline must not be able
# to write a line of its own into it.
#
# Scope of that property, stated exactly: it holds for the report of
# sdk_control_batch (its headline, including a failed batch's, and its step
# lines, whose number is capped) and for the lines sdk_component_action and
# sdk_element_action add to a success. It does not cover a refused single
# action, which ``error_result`` renders, nor the 17 per-verb tools: both are
# older and print an app's ``error`` as it came.
STEP_LABEL_LIMIT = 80
# What a step's answer carries besides what the step did: its verdict, error,
# code and timing are on the step's own line, and its effect verification (when
# one was asked for) is a line of its own.
_STEP_BOOKKEEPING = frozenset(
    {
        "success",
        "error",
        "code",
        "durationMs",
        "timestamp",
        "requestId",
        "effectVerification",
    }
)


def _quoted(label: str, limit: int) -> str:
    """``label`` as ONE bounded line, inside double quotes, JSON-escaped.

    A quote or backslash in it is escaped the way a JSON string escapes it, so
    the label cannot end its own quotes and write more of the line.
    """
    escaped = label.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{_shown(escaped, limit)}"'


def _shown_or_unknown(value: Any) -> str:
    """``_shown`` for a field the app sent, ``UNKNOWN`` for one it left out."""
    return "UNKNOWN" if value is None or value == "" else _shown(value)


def _json_text(value: Any, *, indent: int | None = None) -> str:
    """``value`` as JSON text that is safe to put in a reply.

    A result nested too deep for the encoder falls back to the compact form,
    and past that to one line saying how deep it is, so an action that ran still
    reads as having run.

    Non-ASCII text stays as written (``ensure_ascii=False``): a length is then
    the count of characters a reader sees, and a cut cannot land inside the
    six-character escape of one of them. The few characters that would break a
    line or the reply's encoding are written as ``\\uXXXX`` escapes, which JSON
    allows anywhere inside a string.
    """
    try:
        text = _dump_json(value, indent)
    except RecursionError:
        # ``indent`` nests the encoder's own calls about three times as deep as
        # the compact form does, so a result that fits one may not fit the other.
        try:
            text = _dump_json(value, None)
        except RecursionError:
            return f"[result nested {_depth(value)} levels deep: too deeply nested to show]"
    return _visible(text)


def _dump_json(value: Any, indent: int | None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        default=str,
    )


def _depth(value: Any) -> int:
    """How many levels of list or dict ``value`` nests, counted without recursion."""
    deepest = 0
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, dict):
            children: list[Any] = list(item.values())
        elif isinstance(item, list):
            children = item
        else:
            continue
        deepest = max(deepest, level)
        stack.extend((child, level + 1) for child in children)
    return deepest


def _clip_json_text(text: str, limit: int, advice: str = "") -> str:
    """``text`` cut to ``limit`` characters and marked with its real length.

    A cut that would end inside a JSON escape (a lone backslash, or part of a
    ``\\uXXXX``) backs up to before it, so the kept text never ends in a
    fragment. ``advice`` follows the length inside the marker.
    """
    if len(text) <= limit:
        return text
    kept = text[:limit]
    cut = _CUT_ESCAPE.search(kept)
    if cut:
        kept = kept[: cut.start(1)]
    return f"{kept}... [{len(text)} chars total{advice}]"


def _yes_no(value: Any) -> str:
    """``yes`` / ``no`` for a boolean; anything else is UNKNOWN, not ``no``."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "UNKNOWN"


def _duration(value: Any) -> str | None:
    """``12ms`` for a duration the app sent; ``None`` for anything that is not one.

    A duration is a finite, non-negative number. A string, a boolean, NaN, an
    infinity, a negative, an integer past a float's range, or a number too long
    to show on a line is not a measurement, so nothing is shown for it.
    """
    milliseconds = _finite_ms(value)
    if milliseconds is None:
        return None
    digits = f"{milliseconds:.0f}"
    return f"{digits}ms" if len(digits) < SHORT_FIELD_LIMIT else None


def _milliseconds(value: Any) -> str:
    """`` in 12ms`` for a duration the app sent; nothing for one it did not."""
    took = _duration(value)
    return f" in {took}" if took else ""


def _count(value: Any) -> str:
    """A count the app sent, bounded; ``unknown`` for one it did not send as a number."""
    return _shown(count_or_unknown(value))


def _result_block(result: Any) -> str:
    """An action's own ``result`` as indented JSON; nothing when it sent none.

    Clipped at RESULT_LIMIT characters, marked with the real length and with
    where the rest is: only in the app, which the caller reaches by asking for less.
    """
    if result is None:
        return ""
    advice = (
        f", the first {RESULT_LIMIT} shown. The whole answer exists only in the "
        "app: narrow the action's params to ask for less."
    )
    return "\nResult:\n" + _clip_json_text(
        _json_text(result, indent=2), RESULT_LIMIT, advice
    )


def _effect_verification_line(verification: Any) -> str | None:
    """One line for an action response's ``effectVerification``, or None.

    The app compares what the action's declaration predicted with what it
    observed (ui-bridge ``control/effect-types.ts`` EffectVerification). An
    action can succeed and still not have done what was predicted, so the
    verdict is reported beside the success, never folded into it. Every field
    is the app's, so each is bounded and kept to the one line.
    """
    if not isinstance(verification, dict):
        return None
    outcome = verification.get("outcome")
    containment = as_dict(verification.get("containment"))
    return (
        "Effect verification: "
        f"{_shown(outcome) if isinstance(outcome, str) and outcome else 'UNKNOWN'} "
        f"(cause: {_shown_or_unknown(verification.get('cause'))}; every predicted "
        f"change observed: {_yes_no(containment.get('predictedSubsetObserved'))}; "
        f"every observed change predicted: "
        f"{_yes_no(containment.get('observedSubsetPredicted'))}; coverage: "
        f"{_shown_or_unknown(containment.get('coverage'))})"
    )


def _component_action_result(
    component_id: str, action_id: str, data: Any
) -> ToolResult:
    """sdk_component_action's outcome, read from the action response's own ``success``.

    A refused action arrives as ``{success: true, data: {success: false, error,
    code?}}`` over HTTP and as the bare ``{success: false, ...}`` from a
    WebSocket app (``ComponentActionResponse`` in ui-bridge ``control/
    types.ts``); the client reports both as a failed request
    (``UIBridgeClient._request``), so what reaches here either says
    ``success: true`` or says nothing. Nothing upstream settles a component
    action's verdict (the runner settles an element action's), so an answer
    without one is UNKNOWN, never a success.
    """
    response = as_dict(data)
    outcome = response.get("success")
    named = f"{component_id}.{action_id}"
    if outcome is not True:
        return tool_error(
            f"Component action {named} outcome UNKNOWN: the response carried no "
            f"boolean 'success' (got {_shown(repr(outcome))}). This is not a "
            "success."
        )
    took = _milliseconds(response.get("durationMs"))
    reply = f"Component action {named} succeeded{took}."
    reply += _result_block(response.get("result"))
    verification = _effect_verification_line(response.get("effectVerification"))
    if verification is not None:
        reply += "\n" + verification
    return text(reply)


def _step_payload(data: Any) -> Any:
    """What a batch step's answer says beyond its verdict.

    An action or componentAction step's answer is the action's response: its
    ``result`` is the part the caller asked for. Anything else (a snapshot
    step's snapshot, a failed action's ``failureDetails``) is quoted without the
    bookkeeping the step's own line already carries.
    """
    if not isinstance(data, dict):
        return data
    if "result" in data:
        return data["result"]
    return {key: value for key, value in data.items() if key not in _STEP_BOOKKEEPING}


def _step_reason(step: dict[str, Any]) -> str:
    """A step's own code and error as one bounded line, or nothing."""
    code = step.get("code")
    tag = f"[code={_shown(code)}] " if isinstance(code, str) and code else ""
    error = step.get("error")
    message = _shown(error, FIELD_LIMIT) if error else ""
    return f"{tag}{message}".strip()


def _batch_step_lines(entry: Any) -> list[str]:
    """One batch step's line, and the answer it quotes.

    The line is built from the app's own scalars, every one bounded and kept to
    one line (``_shown``), so a step is one line however its label reads.
    """
    step = as_dict(entry)
    verdict = step.get("success")
    label = step.get("label")
    named = (
        f" {_quoted(label, STEP_LABEL_LIMIT)}"
        if isinstance(label, str) and label.strip()
        else ""
    )
    mark = "OK" if verdict is True else "FAILED" if verdict is False else "UNKNOWN"
    index = step.get("index")
    kind = step.get("type")
    line = (
        f"  [{'?' if index is None else _shown(index)}] "
        f"{_shown(kind) if kind else '?'}{named} {mark}"
    )
    reason = _step_reason(step)
    if verdict is not True and reason:
        line += f": {reason}"
    took = _duration(step.get("durationMs"))
    line += f" ({took})" if took else ""
    lines = [line]
    data = step.get("data")
    payload = _step_payload(data)
    if payload not in (None, "", [], {}):
        lines.append(
            f"      {_clip_json_text(_json_text(payload), BATCH_STEP_DATA_LIMIT)}"
        )
    # A step run with verifyEffect answers with the verdict beside its result.
    verification = _effect_verification_line(as_dict(data).get("effectVerification"))
    if verification is not None:
        lines.append(f"      {verification}")
    return lines


def _batch_report(batch: dict[str, Any], sent: int) -> str:
    """A batch's verdict line, then one entry per step that ran, in order.

    At most ``sent + 1`` entries are rendered, ``sent`` being the number of steps
    the request carried: an app answers one entry per step that ran, so more
    than that is the app's own excess, and the one extra shows that it is there.
    The rest is one line saying how many were not shown.

    Reads ui-bridge ``control/control-batch.ts`` ControlBatchResponse:
    ``results`` holds the steps that ran, and a step after a failure under
    stop-on-error did not run and is counted in ``skippedCount``. A count the
    app did not send is ``unknown``, never a defaulted zero.
    """
    verdict = batch.get("success")
    head = (
        "succeeded"
        if verdict is True
        else "FAILED"
        if verdict is False
        else "outcome UNKNOWN"
    )
    lines = [
        f"Batch {head}: {_count(batch.get('completed'))} of "
        f"{_count(batch.get('total'))} steps ran "
        f"({_count(batch.get('succeededCount'))} succeeded, "
        f"{_count(batch.get('failedCount'))} failed, "
        f"{_count(batch.get('skippedCount'))} not run)"
        f"{_milliseconds(batch.get('durationMs'))}."
    ]
    entries = as_list(batch.get("results"))
    for entry in entries[: sent + 1]:
        lines.extend(_batch_step_lines(entry))
    if len(entries) > sent + 1:
        lines.append(f"  [{len(entries) - sent - 1} more entries not shown]")
    skipped = batch.get("skippedCount")
    if is_number(skipped) and skipped > 0:
        lines.append(
            f"  {_count(skipped)} step(s) not run: an earlier step failed and "
            "stop_on_error stopped the batch."
        )
    return "\n".join(lines)


def _batch_result(data: Any, sent: int) -> ToolResult:
    """sdk_control_batch's answer, read from the batch's own ``success``.

    A failed batch arrives as a failed request (``_batch_failure_text`` reports
    it, with the steps when its ``data`` still holds them), so what reaches here
    either says ``success: true`` with its per-step ``results`` or says less, and
    a batch whose steps cannot be read back is UNKNOWN, never a success.
    """
    batch = as_dict(data)
    verdict = batch.get("success")
    if verdict is not True:
        return tool_error(
            "Batch outcome UNKNOWN: the response carried no boolean 'success' "
            f"(got {_shown(repr(verdict))}). This is not a success."
        )
    if not isinstance(batch.get("results"), list):
        return tool_error(
            "Batch outcome UNKNOWN: the response carried no 'results' list, so "
            "whether each step ran is not known. This is not a success."
        )
    return text(_batch_report(batch, sent))


# What a failed batch says when its answer carries no per-step results.
_NO_STEP_RESULTS = (
    "Per-step results: UNAVAILABLE. This failure carries none, so it does not say "
    "which steps ran. If the request reached the app, steps before the failure may "
    "have taken effect: read the app's state before assuming either."
)


def _failure_headline(response: UIBridgeResponse) -> str:
    """``describe_error`` with the app's error and code as bounded single lines.

    The same ``[code=... status=...] message`` shape, but every word the app
    wrote goes through ``_shown``: an error or a code with a newline in it
    cannot write a line of the report that follows.
    """
    tags: list[str] = []
    if response.code is not None:
        tags.append(f"code={_shown(response.code)}")
    if response.status is not None:
        tags.append(f"status={response.status}")
    message = (
        _shown(response.error, FIELD_LIMIT)
        if response.error is not None
        else "no error message"
    )
    return f"[{' '.join(tags)}] {message}" if tags else message


def _batch_failure_text(response: UIBridgeResponse, sent: int) -> str:
    """Why a batch call failed: the request's error, then the steps when it has them.

    A batch that ran and failed answers its whole body (the steps that ran
    before the failure) beside the error where the app's failed answer reaches
    this server whole, as a WebSocket app's does, and that body is what says
    which step failed and what the ones before it did. An HTTP app's failed
    answer reaches this server as its error text only (the runner drops the
    app's code and retryable), and a request that never reached the batch has
    only the error: with no per-step results the text says so, because a bare
    error reads as a batch that ran no step.
    """
    failure = f"Error: {_failure_headline(response)}"
    batch = as_dict(response.data)
    if not isinstance(batch.get("results"), list):
        return f"{failure}\n{_NO_STEP_RESULTS}"
    return f"{failure}\n{_batch_report(batch, sent)}"


def _route_id_problem(argument: str, value: Any, *, in_path: bool = True) -> str | None:
    """Why ``value`` cannot go out as the ``argument`` id, or ``None`` when it can.

    Scope: this gate covers ``sdk_component_action`` and ``sdk_element_action``
    and the request THIS SERVER sends to the runner. There an id is one
    percent-encoded path segment (``app_id`` rides the query instead,
    ``in_path=False``), so ``/``, ``?`` and ``#`` stay inside it. An empty id
    leaves no segment, and ``.`` and ``..`` survive the encoding and are then
    path steps the HTTP layer resolves before the request leaves, so they are
    refused. A refusal here means nothing was sent.

    It does not cover the 17 per-verb tools, which forward an element id
    unchecked, and it cannot cover the runner: the runner decodes an id again
    and splices it into an HTTP app's path (``sdk_client.rs``), so an id such as
    ``a%2F..%2Fb`` is still the runner's to handle.
    """
    if not isinstance(value, str):
        return f"{argument} must be a string, got {type(value).__name__}. Nothing was sent."
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return (
            f"{argument} holds a lone surrogate, which is not text that can be "
            "sent. Nothing was sent: pass the ID the app registered it under."
        )
    if not value:
        return (
            f"{argument} is empty. Nothing was sent: pass the ID the app "
            "registered it under."
        )
    if in_path and value in (".", ".."):
        return (
            f"{argument} is '{value}', which the HTTP layer reads as a path step "
            "and not as a name, so it would aim the call at another route. "
            "Nothing was sent: pass the ID the app registered it under."
        )
    return None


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
    types.Tool(
        name="sdk_component_action",
        description=f"""Invoke a registered ACTION on a component in the SDK app.

A component declares its own actions. A Scene Bridge scene (component
`scene:<sceneId>`) answers camera.set, pick and readback. Its time actions
(time.freeze, time.step, time.setWorldTime, time.resume) exist only in a
non-production build whose app opts into the ui-bridge-scene dev time controls;
on any other app they are an unknown action. The component_id is the ID the app
registered the component under (a Scene Bridge scene is `scene:<sceneId>`):
this server has no tool that lists components, so take it from the app. A
component or action the app does not know is refused.

Returns the action's own answer: its result, its duration and, when
verify_effect asked for it, the predicted-versus-observed effect verdict. A
result is quoted up to {RESULT_LIMIT} characters; a longer one is clipped with
its real length, and the whole answer exists only in the app, so ask for less
with narrower params. A refused action is an error carrying the action's own
code (for example time_not_frozen). To run several actions in order as one
command, use sdk_control_batch.""",
        inputSchema={
            "type": "object",
            "properties": {
                "component_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "The component's registered ID "
                        "(a Scene Bridge scene is 'scene:<sceneId>')"
                    ),
                },
                "action_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "The component action to run (e.g. 'camera.set')",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "The action's params, e.g. "
                        '{"position": [0, 2, 5], "target": [0, 0, 0]} for camera.set'
                    ),
                },
                "verify_effect": {
                    "type": "boolean",
                    "description": (
                        "true: verify the action's predicted effect even where "
                        "the app has verification off. false: skip it even where "
                        "the action's own declaration would turn it on. Omitted: "
                        "the app decides."
                    ),
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "description": (
                        "The action's own timeout in milliseconds: the app "
                        "abandons the action when it elapses. Omitted: none. "
                        "The runner gives up on any call to an app after 30 "
                        "seconds whatever this says: an action still running "
                        "then fails with a timeout error while the app may "
                        "keep running it, so its outcome is UNKNOWN, not "
                        "failed."
                    ),
                },
                "app_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Dispatch to this registered app instead of the active "
                        "SDK connection"
                    ),
                },
            },
            "required": ["component_id", "action_id"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="sdk_element_action",
        description=f"""Run any action on an element in the SDK app by name.

The generic form of sdk_click, sdk_type and the other per-verb tools: the
action is a standard verb (click, type, ...) or a custom action the element's
entity declares. A Scene Bridge entity is the element
'scene:<sceneId>:<entityId>'.

Returns the action's own result, quoted up to {RESULT_LIMIT} characters (a longer
one is clipped with its real length; ask for less with narrower params).
Accepts refs like @e1 from agent_mode snapshots.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "The element's registered ID or agent ref (@e1)",
                },
                "action": {
                    "type": "string",
                    "description": "The action to run: a standard verb or a custom action name",
                },
                "params": {
                    "type": "object",
                    "description": (
                        'The action\'s params, e.g. {"text": "hello"} for type'
                    ),
                },
            },
            "required": ["element_id", "action"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="sdk_control_batch",
        description="""Run an ordered batch of steps in the SDK app as one command.

Each step is an action on an element, an action on a component, a wait, or a
snapshot. The batch runs in the app without a round trip per step and answers
with one entry per step that ran: its verdict, its timing and its own answer
(an action's result, and its effect verification when one was asked for).

With stop_on_error (the default) the first failed step ends the batch, and the
steps after it are reported as not run. A failed batch is an error. It lists the
steps that ran only where the app's failed answer reaches this server whole, as
a WebSocket app's does. An HTTP app's failed batch arrives as its error alone,
and the reply then says the per-step results are UNAVAILABLE: which steps ran,
and whether any took effect, is UNKNOWN, so read the app's state before assuming
either.

A batch is ONE call to the app, and the runner gives up on any call to an app
after 30 seconds. The waits, and the time each componentAction step is given
(its timeoutMs), count toward it. A batch still running then fails with a
timeout error while the app may keep running its steps, so their outcome is
UNKNOWN, not failed: keep a batch's planned time well under 30 seconds.

Step forms:
  {"type": "action", "id": "<elementId>", "request": {"action": "<action>", "params": {...}}}
  {"type": "componentAction", "componentId": "<componentId>", "actionId": "<actionId>", "params": {...}}
  {"type": "wait", "ms": <milliseconds>}
  {"type": "snapshot"}
Give any step a "label" and it is echoed on its entry. Element ids are registered
IDs (a Scene Bridge entity is 'scene:<sceneId>:<entityId>'); agent refs like @e1
are not resolved inside steps.

A componentAction step is sdk_component_action as one step. Beside componentId
and actionId it takes that tool's request, all optional, under the app's own
names: params, verifyEffect (not verify_effect), timeoutMs (not timeout_ms) and
requestId. Its entry carries the action's own answer (result, effectVerification),
and an action the app refuses fails the batch exactly as a failed action step
does. A step runs in the tab its batch was sent to, so a componentAction step
that carries tabId or targetTabId as a key of its own, with any value, is
refused as that step and runs nothing.

Example, a Scene Bridge flow as ONE call, on an app that opted into the dev time
controls (see sdk_component_action): freeze the scene, set the camera, step one
frame, then snapshot:
  [{"type": "componentAction", "componentId": "scene:main", "actionId": "time.freeze"},
   {"type": "componentAction", "componentId": "scene:main", "actionId": "camera.set",
    "params": {"position": [0, 2, 5], "target": [0, 0, 0]}},
   {"type": "componentAction", "componentId": "scene:main", "actionId": "time.step",
    "params": {"n": 1}},
   {"type": "snapshot"}]

An app whose ui-bridge predates the componentAction step refuses it as an
unknown step, which is reported as a failed batch. Send those actions one at a
time with sdk_component_action instead.""",
        inputSchema={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "description": (
                                    "'action', 'componentAction', 'wait' or 'snapshot'"
                                ),
                            },
                            "label": {
                                "type": "string",
                                "description": "Echoed on the step's entry",
                            },
                            "id": {
                                "type": "string",
                                "minLength": 1,
                                "description": (
                                    "action step: the element's registered ID "
                                    "('elementId' and 'element_id' are read too)"
                                ),
                            },
                            "request": {
                                "type": "object",
                                "description": (
                                    "action step: the action request, "
                                    '{"action": "<action>", "params": {...}}'
                                ),
                            },
                            "ms": {
                                "type": "number",
                                "description": (
                                    "wait step: milliseconds to wait (the app "
                                    "bounds a step and a whole batch to 60000; "
                                    "the runner gives up on the whole call "
                                    "after 30 seconds)"
                                ),
                            },
                            "componentId": {
                                "type": "string",
                                "minLength": 1,
                                "description": (
                                    "componentAction step: the component's "
                                    "registered ID (a Scene Bridge scene is "
                                    "'scene:<sceneId>')"
                                ),
                            },
                            "actionId": {
                                "type": "string",
                                "minLength": 1,
                                "description": (
                                    "componentAction step: the component action "
                                    "to run (e.g. 'camera.set')"
                                ),
                            },
                            "params": {
                                "type": "object",
                                "description": (
                                    "componentAction step: the action's params"
                                ),
                            },
                            "verifyEffect": {
                                "type": "boolean",
                                "description": (
                                    "componentAction step: true verifies the "
                                    "action's predicted effect, false skips it, "
                                    "omitted lets the app decide"
                                ),
                            },
                            "timeoutMs": {
                                "type": "number",
                                "description": (
                                    "componentAction step: the action's own "
                                    "timeout in milliseconds (the runner gives "
                                    "up on the whole call after 30 seconds)"
                                ),
                            },
                            "requestId": {
                                "type": "string",
                                "description": (
                                    "componentAction step: an ID of your own, "
                                    "echoed on the action's response"
                                ),
                            },
                        },
                        "required": ["type"],
                    },
                    "description": "The steps, run in order",
                },
                "stop_on_error": {
                    "type": "boolean",
                    "description": (
                        "Stop at the first failed step (default true). false "
                        "runs every step whatever fails."
                    ),
                },
            },
            "required": ["steps"],
            "additionalProperties": False,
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
            f"Element list UNKNOWN{filter_desc}: none proven present. "
            f"{' '.join(notes)}"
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


async def _sdk_component_action(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    component_id = arguments["component_id"]
    action_id = arguments["action_id"]
    app_id = arguments.get("app_id")
    problem = (
        _route_id_problem("component_id", component_id)
        or _route_id_problem("action_id", action_id)
        or (
            _route_id_problem("app_id", app_id, in_path=False)
            if app_id is not None
            else None
        )
    )
    if problem:
        return tool_error(problem)
    response = await ui_client.sdk_component_action(
        component_id,
        action_id,
        arguments.get("params"),
        verify_effect=arguments.get("verify_effect"),
        timeout_ms=arguments.get("timeout_ms"),
        app_id=app_id,
    )
    if not response.success:
        return error_result(response)
    return _component_action_result(component_id, action_id, response.data)


async def _sdk_element_action(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    # The raw argument is gated before a ref is resolved: a non-string
    # id would otherwise fail inside the ref lookup, not as a refusal.
    element_id = arguments["element_id"]
    problem = _route_id_problem("element_id", element_id)
    if not problem:
        element_id = runtime.ref_manager.resolve(element_id)
        problem = _route_id_problem("element_id", element_id)
    if problem:
        return tool_error(problem)
    action = arguments["action"]
    response = await ui_client.sdk_element_action(
        element_id, action, arguments.get("params")
    )
    if not response.success:
        return error_result(response)
    msg = f"Executed action '{action}' on element: {element_id}"
    msg += _result_block(as_dict(response.data).get("result"))
    msg += format_action_error_info(response.data, bounded=True)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_control_batch(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    sent = len(arguments["steps"])
    response = await ui_client.sdk_control_batch(
        arguments["steps"], arguments.get("stop_on_error")
    )
    if not response.success:
        return tool_error(_batch_failure_text(response, sent))
    return _batch_result(response.data, sent)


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
        "sdk_component_action": _sdk_component_action,
        "sdk_element_action": _sdk_element_action,
        "sdk_control_batch": _sdk_control_batch,
    },
)
