"""MCP Server for UI Bridge - enables AI to inspect and interact with UI elements.

This server provides tools for:
- Inspecting UI element positions, bounds, and state
- Interacting with elements (click, type, focus)
- Working with both the runner's own UI (Control mode) and SDK-integrated apps (SDK mode)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from . import runtime
from .agent_view import (
    RefManager,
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
from .capture import (
    _LOSSLESS_CONTRACT,
    _annotated_result,
    _capture_frame,
    _capture_target,
    _css_viewport,
    _displayable,
    _encode_delta_locked,
    _frame_format,
    _image_problem_off_loop,
    _native_capture_result,
    _reset_delta_locked,
    _unknown_format_text,
)
from .client import (
    AI_ASSERT_STATES,
    FIELD_LIMIT,
    UIBridgeResponse,
    _finite_ms,
)
from .diff_render import (
    _format_diff,
)
from .element_action_params import (
    DRAG_POINT_PROPERTIES,
    describe_sent,
    drag_point_params,
    pointer_params,
    pointer_properties,
)
from .elements import (
    element_state,
    is_content_element,
    stated_content_role,
)
from .render import _CUT_ESCAPE as _CUT_ESCAPE
from .render import SHORT_FIELD_LIMIT as SHORT_FIELD_LIMIT
from .render import _shown as _shown
from .render import _visible as _visible
from .results import ToolResult
from .results import as_dict as _as_dict
from .results import as_list as _as_list
from .results import code_tag as _code_tag
from .results import count_or_unknown as _count_or_unknown
from .results import error_result as _error_result
from .results import is_number as _number
from .results import text as _text
from .results import tool_error as _tool_error
from .screenshot import (
    AnnotationOptions,
    create_before_after,
    crop_to_element,
    diff_screenshots,
    generate_visual_description,
    mime_type_for_format,
)
from .tools import registry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# MCP Server instance
server = Server("ui-bridge-mcp")


# =============================================================================
# Failures that arrive inside a success envelope
# =============================================================================
#
# Some producers answer a failure with ``success: true``: the request worked,
# but what it asked for did not happen. Each helper below reads the producer's
# own verdict field and flags the failure. A verdict field that is absent or not
# a boolean is UNKNOWN, and UNKNOWN is never reported as a success.


def _assertion_result(text: str, state: str, data: Any) -> ToolResult:
    """sdk_ai_assert's verdict, read from the SDK's own ``passed`` field.

    A failed assertion arrives as ``{success: true, data: {passed: false,
    failureReason, failureCode}}``: the SDK's executor returns ``passed: false``
    instead of throwing (ui-bridge ``ai/assertions.ts`` assert; ``server/
    handlers.ts`` aiAssert; ``AssertionResult`` in ``ai/types.ts``).
    """
    result = _as_dict(data)
    passed = result.get("passed")
    stated = f"'{text}' {AI_ASSERT_STATES[state].claim}"
    if passed is True:
        return [types.TextContent(type="text", text=f"Assertion passed: {stated}")]
    if passed is not False:
        return _tool_error(
            f"Assertion result UNKNOWN: expected {stated}, but the response "
            f"carried no boolean 'passed' (got {passed!r}). This is not a pass."
        )
    lines = [
        f"Assertion failed: {_code_tag(result.get('failureCode'))}expected {stated}"
    ]
    for label, key in (
        ("Reason", "failureReason"),
        ("Actual", "actual"),
        ("Suggestion", "suggestion"),
    ):
        value = result.get(key)
        if value is not None and value != "":
            lines.append(f"  {label}: {value}")
    return _tool_error("\n".join(lines))


def _nl_action_result(instruction: str, data: Any) -> ToolResult:
    """sdk_ai_execute's outcome, read from the action result's own ``success``.

    A failed action arrives as ``{success: true, data: {success: false, error,
    errorCode}}``: the request worked, the action did not (``NLActionResponse``
    in ui-bridge ``ai/types.ts``; ``server/handlers.ts`` aiExecute answers
    ``success(result)`` whatever the result says). The client reports that
    shape as a failed request (``UIBridgeClient._request``), so what reaches
    here either says ``success: true`` or says nothing.
    """
    result = _as_dict(data)
    outcome = result.get("success")
    if outcome is True:
        text = f"Executed: {instruction}" + format_action_error_info(result)
        return [types.TextContent(type="text", text=text)]
    return _tool_error(
        f"Action outcome UNKNOWN for '{instruction}': the response carried no "
        f"boolean 'success' (got {outcome!r}). This is not a success."
    )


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
# action, which ``_error_result`` renders, nor the 17 per-verb tools: both are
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
    return _shown(_count_or_unknown(value))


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
    containment = _as_dict(verification.get("containment"))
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
    response = _as_dict(data)
    outcome = response.get("success")
    named = f"{component_id}.{action_id}"
    if outcome is not True:
        return _tool_error(
            f"Component action {named} outcome UNKNOWN: the response carried no "
            f"boolean 'success' (got {_shown(repr(outcome))}). This is not a "
            "success."
        )
    took = _milliseconds(response.get("durationMs"))
    text = f"Component action {named} succeeded{took}."
    text += _result_block(response.get("result"))
    verification = _effect_verification_line(response.get("effectVerification"))
    if verification is not None:
        text += "\n" + verification
    return _text(text)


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
    step = _as_dict(entry)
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
    verification = _effect_verification_line(_as_dict(data).get("effectVerification"))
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
    entries = _as_list(batch.get("results"))
    for entry in entries[: sent + 1]:
        lines.extend(_batch_step_lines(entry))
    if len(entries) > sent + 1:
        lines.append(f"  [{len(entries) - sent - 1} more entries not shown]")
    skipped = batch.get("skippedCount")
    if _number(skipped) and skipped > 0:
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
    batch = _as_dict(data)
    verdict = batch.get("success")
    if verdict is not True:
        return _tool_error(
            "Batch outcome UNKNOWN: the response carried no boolean 'success' "
            f"(got {_shown(repr(verdict))}). This is not a success."
        )
    if not isinstance(batch.get("results"), list):
        return _tool_error(
            "Batch outcome UNKNOWN: the response carried no 'results' list, so "
            "whether each step ran is not known. This is not a success."
        )
    return _text(_batch_report(batch, sent))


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
    batch = _as_dict(response.data)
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

# A tool that dropped ``monitor`` refuses it rather than ignoring it.
_MONITOR_DROPPED_TOOLS = frozenset(
    {
        "ui_annotated_screenshot",
        "sdk_annotated_screenshot",
        "ui_element_screenshot",
        "sdk_element_screenshot",
        "sdk_screenshot_diff",
        "sdk_screenshot_baseline_save",
        "sdk_screenshot_before",
        "sdk_screenshot_after",
        "sdk_screenshot_delta",
        "sdk_visual_description",
    }
)


def _percent(value: Any) -> str:
    """A 0-1 score as a percentage; UNKNOWN when the producer sent none."""
    return f"{value:.0%}" if _number(value) else "UNKNOWN"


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
    types.Tool(
        name="sdk_ai_search",
        description="""Search for elements by natural language description.

Finds elements matching a text description using AI.
Example: 'the login button' or 'email input field'

Supports optional content filters to narrow results to specific content types.""",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Natural language description of the element to find",
                },
                "content_role": {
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
                    "description": (
                        "Filter results to elements with this content role. "
                        "Example: 'metric' to find only metric/statistic values."
                    ),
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
                        "Filter results to elements matching these content types. "
                        "Example: ['heading', 'badge'] to only search headings and badges."
                    ),
                },
            },
            "required": ["text"],
        },
    ),
    types.Tool(
        name="sdk_find",
        description="""Find an element by natural language description with spatial and relational context.

More powerful than sdk_ai_search — handles spatial references, container scoping,
ordinals, state filters, and auto-detects active modals.

Examples:
- "close button near Terminal 1 tab"
- "email input in the login form"
- "the third row in the table"
- "disabled save button"
- "save button" (when a modal is open, auto-prefers the modal's save button)

Returns: element ID, confidence, match reasons, and alternatives for disambiguation.""",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural language element description. "
                        "Supports spatial refs ('near X', 'above Y'), "
                        "containers ('in the form'), ordinals ('third item'), "
                        "and state filters ('disabled button')."
                    ),
                },
                "context": {
                    "type": "string",
                    "description": "Optional context hint (e.g., 'in the dialog', 'sidebar')",
                },
                "confidence_threshold": {
                    "type": "number",
                    "description": "Minimum confidence threshold 0-1 (default: 0.5)",
                },
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="sdk_ai_execute",
        description="""Execute an action by natural language instruction.

Interprets the instruction and performs the appropriate action.
Example: 'click the Submit button' or 'type hello into the search field'""",
        inputSchema={
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Natural language instruction to execute",
                },
            },
            "required": ["instruction"],
        },
    ),
    types.Tool(
        name="sdk_ai_assert",
        description="""Assert that an element is in a state.

Finds the element by ID or description and checks the state. A failed
assertion returns an error carrying the SDK's failure reason and code.
Example: assert 'error message' is 'hidden'

With no SDK app connected, the runner checks its own UI instead, and reads
the assertion as a sentence: a description containing "no", "not" or a state
word can then be read as a different assertion.""",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Element ID or description to find",
                },
                "state": {
                    "type": "string",
                    "enum": list(AI_ASSERT_STATES),
                    "description": "State to assert (default: exists)",
                },
            },
            "required": ["text"],
        },
    ),
    types.Tool(
        name="sdk_page_summary",
        description="""Get an AI-friendly summary of the current page.

Returns a structured summary of the page layout, navigation,
key elements, and overall state.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_screenshot",
        description="""Capture a screenshot of an SDK app or device through the runner's
POST /ui-bridge/vision/capture route.

Returns the image (the runner's default `claude` contract), with its pixel size and
the runner's cache-key hash.""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
            },
            "required": ["target"],
        },
    ),
    # Page Navigation Tools
    types.Tool(
        name="sdk_page_refresh",
        description="""Refresh the current page in the connected SDK app.

Triggers a full page reload. The UI Bridge connection will
re-establish automatically after the page reloads.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_page_navigate",
        description="""Navigate the connected SDK app to a specific URL.

Changes the page location. Useful for navigating to a different
route or page within the app.""",
        inputSchema={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to navigate to (e.g., 'http://localhost:3001/dashboard')",
                },
            },
            "required": ["url"],
        },
    ),
    types.Tool(
        name="sdk_page_go_back",
        description="""Go back in browser history in the connected SDK app.

Equivalent to clicking the browser's back button.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_page_go_forward",
        description="""Go forward in browser history in the connected SDK app.

Equivalent to clicking the browser's forward button.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    # Cross-App Analysis Tools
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
    # Agent Mode Tools
    types.Tool(
        name="ui_diff",
        description="""Show what changed since the last ui_snapshot.

Returns appeared, disappeared, and modified elements.
Must call ui_snapshot at least once before using this.
If agent_mode was used, includes refs in the output.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_diff",
        description="""Show what changed since the last sdk_snapshot.

Returns appeared, disappeared, and modified elements.
Must call sdk_snapshot at least once before using this.
If agent_mode was used, includes refs in the output.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="ui_annotated_screenshot",
        description="""Capture a screenshot of the runner's UI with element labels overlaid.

Each visible element gets a numbered overlay (@e1, @e2) matching agent mode refs.
Supports annotation modes for different visualization styles:
- "interactive" (default): Only interactive elements (buttons, inputs, links)
- "all": All elements including content
- "validation": Color-code by validation state (red=error, green=valid, orange=required)
- "modal": Dim background, highlight only elements inside the topmost modal
- "state": Color-code by element state (blue=focused, gray=disabled, red=error, green=valid)
- "relationships": Draw connector lines between related elements (aria-controls, labels, etc.)
- "accessibility": Accessibility audit overlay (focus order, touch targets, missing labels)
- "boxmodel": DevTools-style box model overlay (margin/border/padding/content boxes)

Includes viewport indicators (scroll arrows, off-screen count, minimap) when viewport data available.

Supports smart cropping:
- "full" (default): Entire screenshot
- "viewport": Crop to visible viewport area
- "modal": Crop to modal bounds (with padding)""",
        inputSchema={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "interactive",
                        "all",
                        "validation",
                        "modal",
                        "state",
                        "relationships",
                        "accessibility",
                        "boxmodel",
                    ],
                    "description": "Annotation mode. Default: interactive.",
                },
                "crop": {
                    "type": "string",
                    "enum": ["full", "viewport", "modal"],
                    "description": "Crop mode. Default: full.",
                },
                "scale": {
                    "type": "number",
                    "description": "Scale factor (0.25-2.0). Default: 1.0. A resample after annotation; it adds no detail. Any result over 1568px long edge is downscaled back to 1568px.",
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Output format. Default: png.",
                },
                "quality": {
                    "type": "integer",
                    "description": "JPEG/WebP quality (1-100). Default: 85.",
                },
                "highlight_elements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only annotate these element IDs/refs. Overrides mode filtering.",
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_annotated_screenshot",
        description="""Capture a screenshot of an SDK app (`target`) with element labels overlaid.

Each visible element gets a numbered overlay (@e1, @e2) matching agent mode refs.
Supports annotation modes for different visualization styles:
- "interactive" (default): Only interactive elements (buttons, inputs, links)
- "all": All elements including content
- "validation": Color-code by validation state (red=error, green=valid, orange=required)
- "modal": Dim background, highlight only elements inside the topmost modal
- "state": Color-code by element state (blue=focused, gray=disabled, red=error, green=valid)
- "relationships": Draw connector lines between related elements (aria-controls, labels, etc.)
- "accessibility": Accessibility audit overlay (focus order, touch targets, missing labels)
- "boxmodel": DevTools-style box model overlay (margin/border/padding/content boxes)

Includes viewport indicators (scroll arrows, off-screen count, minimap) when viewport data available.

Supports smart cropping:
- "full" (default): Entire screenshot
- "viewport": Crop to visible viewport area
- "modal": Crop to modal bounds (with padding)""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
                "mode": {
                    "type": "string",
                    "enum": [
                        "interactive",
                        "all",
                        "validation",
                        "modal",
                        "state",
                        "relationships",
                        "accessibility",
                        "boxmodel",
                    ],
                    "description": "Annotation mode. Default: interactive.",
                },
                "crop": {
                    "type": "string",
                    "enum": ["full", "viewport", "modal"],
                    "description": "Crop mode. Default: full.",
                },
                "scale": {
                    "type": "number",
                    "description": "Scale factor (0.25-2.0). Default: 1.0. A resample after annotation; it adds no detail. Any result over 1568px long edge is downscaled back to 1568px.",
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Output format. Default: png.",
                },
                "quality": {
                    "type": "integer",
                    "description": "JPEG/WebP quality (1-100). Default: 85.",
                },
                "highlight_elements": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Only annotate these element IDs/refs. Overrides mode filtering.",
                },
            },
            "required": ["target"],
        },
    ),
    # Element Screenshot Tools
    types.Tool(
        name="ui_element_screenshot",
        description="""Capture a cropped screenshot of a specific element in the runner's UI.

Returns an image cropped to the element's bounding rectangle with configurable padding.
Useful for inspecting individual components without full-page noise.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "Element ID or @ref to capture.",
                },
                "padding": {
                    "type": "integer",
                    "description": "Pixels of padding around element. Default: 16.",
                },
                "scale": {
                    "type": "number",
                    "description": "Scale factor (0.25-2.0). Default: 1.0.",
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Output format. Default: png.",
                },
            },
            "required": ["element_id"],
        },
    ),
    types.Tool(
        name="sdk_element_screenshot",
        description="""Capture a cropped screenshot of a specific element in the SDK app.

Returns an image cropped to the element's bounding rectangle with configurable padding.
Useful for inspecting individual components without full-page noise.""",
        inputSchema={
            "type": "object",
            "properties": {
                "element_id": {
                    "type": "string",
                    "description": "Element ID or @ref to capture.",
                },
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
                "padding": {
                    "type": "integer",
                    "description": "Pixels of padding around element. Default: 16.",
                },
                "scale": {
                    "type": "number",
                    "description": "Scale factor (0.25-2.0). Default: 1.0.",
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Output format. Default: png.",
                },
            },
            "required": ["element_id", "target"],
        },
    ),
    # Screenshot Diffing Tools
    types.Tool(
        name="sdk_screenshot_diff",
        description="""Compare the current SDK app screenshot against a saved baseline.

Returns a diff image highlighting changed regions in red, plus change percentage
and pass/fail result. Save a baseline first with sdk_screenshot_baseline_save.""",
        inputSchema={
            "type": "object",
            "properties": {
                "baseline_key": {
                    "type": "string",
                    "description": "Baseline key to compare against (typically a route/page name).",
                },
                "threshold": {
                    "type": "number",
                    "description": "Max allowed change percentage (0.0-1.0). Default: 0.01 (1%).",
                },
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
            },
            "required": ["baseline_key", "target"],
        },
    ),
    types.Tool(
        name="sdk_screenshot_baseline_save",
        description="""Save the current SDK app screenshot as a baseline for future comparisons.

Use a descriptive key like the route name (e.g., 'dashboard', 'settings-page').
The baseline persists for the duration of this MCP session.""",
        inputSchema={
            "type": "object",
            "properties": {
                "baseline_key": {
                    "type": "string",
                    "description": "Key to save the baseline under (e.g., route name).",
                },
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
            },
            "required": ["baseline_key", "target"],
        },
    ),
    types.Tool(
        name="sdk_screenshot_baseline_list",
        description="""List all saved screenshot baselines.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    # Before/After Comparison Tools
    types.Tool(
        name="sdk_screenshot_before",
        description="""Capture the current SDK app screenshot as the 'before' state.

Call this before performing an action, then use sdk_screenshot_after to
capture the result and get a side-by-side comparison.""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
            },
            "required": ["target"],
        },
    ),
    types.Tool(
        name="sdk_screenshot_after",
        description="""Capture the current state and compare with the saved 'before' screenshot.

Returns a side-by-side comparison image showing before and after states,
plus a diff overlay highlighting changes. Must call sdk_screenshot_before first.""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
                "layout": {
                    "type": "string",
                    "enum": ["side-by-side", "vertical"],
                    "description": "Comparison layout. Default: side-by-side.",
                },
            },
            "required": ["target"],
        },
    ),
    # Visual Description Tool
    types.Tool(
        name="sdk_visual_description",
        description="""Get a structured text description of the SDK app's visual layout.

Returns a verbal summary: page info, viewport size, layout regions (header/sidebar/main/footer),
element type breakdown, interactive vs content count, modal/toast/error status, scroll position.
Useful as a lightweight alternative to screenshots for understanding page layout.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    # Delta/Incremental Screenshot Tool
    types.Tool(
        name="sdk_screenshot_delta",
        description="""Get an incremental screenshot of the SDK app, sending only changed regions.

On first call, returns the full image. On subsequent calls, returns only the tile
patches that changed since the last call. Dramatically reduces bandwidth for agents
taking many sequential screenshots (e.g., monitoring for visual changes).

Returns: text summary of changes + changed tile data as JSON.""",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "The SDK app or device to capture, as the runner knows it: a registered app id, a paired device id, or an adb serial (POST /ui-bridge/vision/capture `target`). Required: without it the runner would capture its own window, not the app.",
                },
                "reset": {
                    "type": "boolean",
                    "description": "Reset delta state, forcing a full capture. Default: false.",
                },
            },
            "required": ["target"],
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

    if name in _MONITOR_DROPPED_TOOLS and "monitor" in arguments:
        return _tool_error(
            f"Error: {name} no longer takes `monitor`: it captures through "
            "POST /ui-bridge/vision/capture, which cannot capture a monitor."
        )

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

        elif name == "sdk_elements":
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
                return _error_result(response)
            # qontinui-runner handle_elements answers {success, data: [element,
            # ...]} on both transports; an SDK app's own /control/elements
            # nests them under `elements`. Anything else is UNKNOWN, not an
            # empty page.
            payload = response.data
            raw = payload.get("elements") if isinstance(payload, dict) else payload
            if not isinstance(raw, list):
                return _tool_error(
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
                            state[field] = truncate_field(
                                state.get(field), max_content_length
                            )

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
                return _tool_error(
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

        elif name == "sdk_discover":
            interactive_only = arguments.get("interactive_only", False)
            include_content = arguments.get("include_content", True)
            content_roles = arguments.get("content_roles")
            response = await ui_client.sdk_discover(
                interactive_only=interactive_only,
                include_content=include_content,
                content_roles=content_roles,
            )
            if not response.success:
                return _error_result(response)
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

        elif name == "sdk_get_element":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            max_content_length = arguments.get("max_content_length")
            response = await ui_client.sdk_element(element_id)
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

        elif name == "sdk_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("click", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.sdk_element_action(element_id, "click", pointer)
            if not response.success:
                return _error_result(response)
            msg = f"Clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_type":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            text = arguments["text"]
            response = await ui_client.sdk_element_action(
                element_id, "type", {"text": text}
            )
            if not response.success:
                return _error_result(response)
            msg = f"Typed '{text}' into element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_clear":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "clear")
            if not response.success:
                return _error_result(response)
            msg = f"Cleared element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_select":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            value = arguments["value"]
            response = await ui_client.sdk_element_action(
                element_id, "select", {"value": value}
            )
            if not response.success:
                return _error_result(response)
            msg = f"Selected '{value}' in element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_focus":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "focus")
            if not response.success:
                return _error_result(response)
            msg = f"Focused element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_blur":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "blur")
            if not response.success:
                return _error_result(response)
            msg = f"Blurred element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_hover":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("hover", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.sdk_element_action(element_id, "hover", pointer)
            if not response.success:
                return _error_result(response)
            msg = f"Hovered element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_double_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("doubleClick", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.sdk_element_action(
                element_id, "doubleClick", pointer
            )
            if not response.success:
                return _error_result(response)
            msg = f"Double-clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_right_click":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            pointer = pointer_params("rightClick", arguments)
            if isinstance(pointer, str):
                return _tool_error(f"Error: {pointer}")
            response = await ui_client.sdk_element_action(
                element_id, "rightClick", pointer
            )
            if not response.success:
                return _error_result(response)
            msg = f"Right-clicked element: {element_id}"
            msg += describe_sent(pointer)
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_scroll":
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
                return _error_result(response)
            msg = f"Scrolled element: {element_id}"
            scroll_info = _as_dict(_as_dict(response.data).get("scrollInfo"))
            if scroll_info.get("changed") is False:
                # An answer, not a failure: scrolling at the limit is a no-op.
                msg += (
                    " (the scroll position did not change: it was already at "
                    "the limit, or the element does not scroll)"
                )
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_check":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "check")
            if not response.success:
                return _error_result(response)
            msg = f"Checked element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_uncheck":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "uncheck")
            if not response.success:
                return _error_result(response)
            msg = f"Unchecked element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_toggle":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "toggle")
            if not response.success:
                return _error_result(response)
            msg = f"Toggled element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_set_value":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            value = arguments["value"]
            response = await ui_client.sdk_element_action(
                element_id, "setValue", {"value": value}
            )
            if not response.success:
                return _error_result(response)
            msg = f"Set value '{value}' on element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_drag":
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
            response = await ui_client.sdk_element_action(element_id, "drag", params)
            if not response.success:
                return _error_result(response)
            msg = f"Dragged {element_id} to {destination}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_submit":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "submit")
            if not response.success:
                return _error_result(response)
            msg = f"Submitted form for element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_reset":
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            response = await ui_client.sdk_element_action(element_id, "reset")
            if not response.success:
                return _error_result(response)
            msg = f"Reset form for element: {element_id}"
            msg += format_action_error_info(response.data)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_component_action":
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
                return _tool_error(problem)
            response = await ui_client.sdk_component_action(
                component_id,
                action_id,
                arguments.get("params"),
                verify_effect=arguments.get("verify_effect"),
                timeout_ms=arguments.get("timeout_ms"),
                app_id=app_id,
            )
            if not response.success:
                return _error_result(response)
            return _component_action_result(component_id, action_id, response.data)

        elif name == "sdk_element_action":
            # The raw argument is gated before a ref is resolved: a non-string
            # id would otherwise fail inside the ref lookup, not as a refusal.
            element_id = arguments["element_id"]
            problem = _route_id_problem("element_id", element_id)
            if not problem:
                element_id = runtime.ref_manager.resolve(element_id)
                problem = _route_id_problem("element_id", element_id)
            if problem:
                return _tool_error(problem)
            action = arguments["action"]
            response = await ui_client.sdk_element_action(
                element_id, action, arguments.get("params")
            )
            if not response.success:
                return _error_result(response)
            msg = f"Executed action '{action}' on element: {element_id}"
            msg += _result_block(_as_dict(response.data).get("result"))
            msg += format_action_error_info(response.data, bounded=True)
            return [types.TextContent(type="text", text=msg)]

        elif name == "sdk_control_batch":
            sent = len(arguments["steps"])
            response = await ui_client.sdk_control_batch(
                arguments["steps"], arguments.get("stop_on_error")
            )
            if not response.success:
                return _tool_error(_batch_failure_text(response, sent))
            return _batch_result(response.data, sent)

        elif name == "sdk_ai_search":
            text = arguments["text"]
            content_role = arguments.get("content_role")
            content_types = arguments.get("content_types")
            response = await ui_client.sdk_ai_search(
                text,
                content_role=content_role,
                content_types=content_types,
            )
            if not response.success:
                return _error_result(response)
            # ui-bridge ai/types.ts SearchResponse: `results` is a list of
            # SearchResult {element, confidence, matchReasons}. An absent
            # `results` is UNKNOWN, not "no elements found".
            results = _as_dict(response.data).get("results")
            if not isinstance(results, list):
                return _tool_error(
                    f"Search result UNKNOWN for '{text}': the response carried no "
                    f"`results` list (got {type(results).__name__}). This is not "
                    "'no elements found'."
                )
            # A result with no element object cannot be shown or filtered. The
            # readable ones are still an answer, but the count of the rest is
            # always said, and an answer made only of them is UNKNOWN.
            readable = [
                (r["element"], r.get("confidence"))
                for r in results
                if isinstance(r, dict) and isinstance(r.get("element"), dict)
            ]
            unreadable = len(results) - len(readable)
            if unreadable and not readable:
                return _tool_error(
                    f"Search result UNKNOWN for '{text}': {unreadable} result(s) "
                    "carried no readable element. This is not 'no elements found'."
                )

            # Client-side content filtering as fallback until SDK handlers
            # support the contentRole/contentTypes parameters natively. The
            # role is read the way the SDK reads it; an element whose
            # contentMetadata is malformed cannot be judged, and is counted
            # rather than read as a non-match.
            ct_set = set(content_types or [])
            hits: list[tuple[dict[str, Any], Any]] = []
            unjudged = 0
            for el, conf in readable:
                if content_role or ct_set:
                    known, role = stated_content_role(el)
                    # Under content_types the element's own type can prove a
                    # match whatever its role says.
                    el_type = el.get("type")
                    type_proves = isinstance(el_type, str) and el_type in ct_set
                    if not known and (content_role or not type_proves):
                        unjudged += 1
                        continue
                    if content_role and role != content_role:
                        continue
                    if ct_set and not type_proves and role not in ct_set:
                        continue
                hits.append((el, conf))

            filters = []
            if content_role:
                filters.append(f"role: {content_role}")
            if content_types:
                filters.append(f"types: {', '.join(content_types)}")
            filter_desc = f" ({'; '.join(filters)})" if filters else ""
            notes = []
            if unreadable:
                notes.append(f"{unreadable} result(s) carried no readable element.")
            if unjudged:
                notes.append(
                    f"{unjudged} result(s) carried a malformed contentMetadata, so "
                    "whether they match the filter is UNKNOWN."
                )

            if not hits:
                if notes:
                    return _tool_error(
                        f"Search result UNKNOWN for '{text}'{filter_desc}: none "
                        f"proven to match. {' '.join(notes)}"
                    )
                return [
                    types.TextContent(
                        type="text",
                        text=f"No elements found matching: {text}{filter_desc}",
                    )
                ]
            lines = [
                f"Found {len(hits)} element(s) matching '{text}'{filter_desc}:",
                "",
            ]
            for el, conf in hits:
                line = format_element_summary(el)
                if isinstance(conf, (int, float)) and not isinstance(conf, bool):
                    line += f" (confidence {conf:.2f})"
                lines.append(line)
            if notes:
                lines += ["", *notes]
            return [types.TextContent(type="text", text="\n".join(lines))]
        elif name == "sdk_find":
            query = arguments["query"]
            context = arguments.get("context")
            confidence_threshold = arguments.get("confidence_threshold")
            response = await ui_client.sdk_ai_find(
                query,
                context=context,
                confidence_threshold=confidence_threshold,
            )
            if not response.success:
                return _error_result(response)
            data = _as_dict(response.data)
            # ui-bridge ai/find.ts FindResult: `found` and `ambiguous` are
            # booleans on every variant. An absent `found` is UNKNOWN, and so
            # is an absent `ambiguous` on a match, where it picks the answer.
            found = data.get("found")
            ambiguous = data.get("ambiguous")
            if not isinstance(found, bool) or (
                found and not isinstance(ambiguous, bool)
            ):
                return _tool_error(
                    f"Find result UNKNOWN for '{query}': the response did not say "
                    f"whether, or how unambiguously, it matched (got "
                    f"found={found!r}, ambiguous={ambiguous!r}). This is not "
                    "'not found'."
                )

            if not found:
                reason = data.get("reason", "No matching element found")
                partial = data.get("partialMatches", [])
                lines = [f"Not found: {reason}"]
                if partial:
                    lines.append("")
                    lines.append("Partial matches:")
                    for p in partial[:3]:
                        pid = p.get("elementId", "?")
                        pconf = p.get("confidence", 0)
                        pdiff = p.get("differentiator", "")
                        lines.append(f"  - {pid} ({pconf:.0%}) {pdiff}")
                return [types.TextContent(type="text", text="\n".join(lines))]

            if ambiguous:
                suggestion = data.get("suggestion", "")
                candidates = data.get("candidates", [])
                lines = [f"Ambiguous match for '{query}':", ""]
                for c in candidates:
                    cid = c.get("elementId", "?")
                    cconf = c.get("confidence", 0)
                    cdiff = c.get("differentiator", "")
                    lines.append(f"  - {cid} ({cconf:.0%}) {cdiff}")
                if suggestion:
                    lines.append("")
                    lines.append(suggestion)
                return [types.TextContent(type="text", text="\n".join(lines))]

            # Successful unique match
            element_id = data.get("elementId", "?")
            confidence = data.get("confidence", 0)
            reasons = data.get("matchReasons", [])
            alternatives = data.get("alternatives", [])

            lines = [f"Found: {element_id} ({confidence:.0%})"]
            if reasons:
                lines.append(f"  Matched by: {', '.join(reasons[:5])}")

            # Show element details if available
            element = data.get("element", {})
            el_type = element.get("type", "")
            el_label = element.get("label", "") or element.get("description", "")
            if el_type or el_label:
                lines.append(f"  [{el_type}] {el_label}")

            if alternatives:
                lines.append(f"  +{len(alternatives)} alternative(s)")

            return [types.TextContent(type="text", text="\n".join(lines))]

        elif name == "sdk_ai_execute":
            instruction = arguments["instruction"]
            response = await ui_client.sdk_ai_execute(instruction)
            if not response.success:
                return _error_result(response, f"Action failed: '{instruction}'")
            return _nl_action_result(instruction, response.data)

        elif name == "sdk_ai_assert":
            text = arguments["text"]
            assert_state = arguments.get("state", "exists")
            response = await ui_client.sdk_ai_assert(text, assert_state)
            if not response.success:
                return _tool_error(
                    f"Assertion could not be evaluated: {response.describe_error()}"
                )
            return _assertion_result(text, assert_state, response.data)

        elif name == "sdk_page_summary":
            response = await ui_client.sdk_ai_summary()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            summary = data.get("summary", json.dumps(data, indent=2))
            return [types.TextContent(type="text", text=summary)]

        elif name == "sdk_page_refresh":
            response = await ui_client.sdk_page_refresh()
            if not response.success:
                return _error_result(response)
            refreshed = response.data or {}
            if refreshed.get("reloaded") is False:
                # No SDK app connected: the runner answered for its own UI,
                # where a refresh is a deliberate no-op (runner page.rs
                # augment_refresh_response).
                return _tool_error(
                    "Page was not refreshed: "
                    f"{refreshed.get('message') or 'the producer reports reloaded: false'}"
                )
            return [types.TextContent(type="text", text="Page refreshed successfully")]

        elif name == "sdk_page_navigate":
            url = arguments.get("url", "")
            if not url:
                return _tool_error("Error: url is required")
            response = await ui_client.sdk_page_navigate(url)
            if not response.success:
                return _error_result(response)
            return [types.TextContent(type="text", text=f"Navigated to: {url}")]

        elif name == "sdk_page_go_back":
            response = await ui_client.sdk_page_go_back()
            if not response.success:
                return _error_result(response)
            return [types.TextContent(type="text", text="Navigated back")]

        elif name == "sdk_page_go_forward":
            response = await ui_client.sdk_page_go_forward()
            if not response.success:
                return _error_result(response)
            return [types.TextContent(type="text", text="Navigated forward")]

        elif name == "sdk_screenshot":
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            frame = await _capture_frame(ui_client, target)
            if not isinstance(frame, dict):
                return frame
            shot_format = _frame_format(frame)
            if shot_format is None:
                return _tool_error(
                    _unknown_format_text(frame, f"Screenshot of '{target}'")
                )
            return [
                types.TextContent(
                    type="text",
                    text=(
                        f"Screenshot of '{target}': {frame['width']}x{frame['height']}px "
                        f"{shot_format} "
                        f"(runner cache key {frame.get('sha256') or 'unknown'})"
                    ),
                ),
                types.ImageContent(
                    type="image",
                    data=frame["base64"],
                    mimeType=mime_type_for_format(shot_format),
                ),
            ]

        # Cross-App Analysis Tools
        elif name == "sdk_analyze_data":
            response = await ui_client.sdk_ai_analyze_data()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            values = data.get("values", {})
            lines = [f"Page Data ({len(values)} values extracted):", ""]
            for label, info in values.items():
                raw = info.get("rawValue", "")
                dtype = info.get("dataType", "unknown")
                lines.append(f"- {label}: {raw} ({dtype})")
            return [types.TextContent(type="text", text="\n".join(lines))]

        elif name == "sdk_analyze_regions":
            response = await ui_client.sdk_ai_analyze_regions()
            if not response.success:
                return _error_result(response)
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

        elif name == "sdk_analyze_structured_data":
            response = await ui_client.sdk_ai_analyze_structured_data()
            if not response.success:
                return _error_result(response)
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
                lines.append(
                    f"List: {lst.get('label', 'untitled')} ({len(items)} items)"
                )
            return [types.TextContent(type="text", text="\n".join(lines))]

        elif name == "sdk_cross_app_compare":
            source_url = arguments["source_url"]
            target_url = arguments["target_url"]
            include_components = arguments.get("include_components", False)

            # Step 1: Connect to source and get snapshot
            connect_resp = await ui_client.sdk_connect(source_url)
            if not connect_resp.success:
                return _tool_error(
                    f"Error connecting to source {source_url}: {connect_resp.describe_error()}"
                )

            source_snap_resp = await ui_client.sdk_ai_snapshot()
            if not source_snap_resp.success:
                return _tool_error(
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
                return _tool_error(
                    f"Error connecting to target {target_url}: {connect_resp.describe_error()}"
                )

            target_snap_resp = await ui_client.sdk_ai_snapshot()
            if not target_snap_resp.success:
                return _tool_error(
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
                return _tool_error(f"Error comparing: {compare_resp.describe_error()}")

            data = compare_resp.data or {}
            scores = data.get("scores")
            if not isinstance(scores, dict):
                # The browser relay answers a stub with no scores
                # (react/commandHandlers.ts crossAppCompare).
                return _tool_error(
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
                        level_str = (
                            f" (h{h.get('level', '?')})" if h.get("level") else ""
                        )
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

        # Agent Mode: Diff Tools
        elif name == "ui_diff":
            response = await ui_client.control_snapshot()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            fallback = await asyncio.to_thread(_native_capture_result, data)
            if fallback is not None:
                return fallback
            elements = data.get("elements", [])
            diff = runtime.control_diff_tracker.update_and_diff(elements)
            if diff is None:
                return _tool_error(
                    "No previous snapshot to diff against. Call ui_snapshot first."
                )
            return [
                types.TextContent(type="text", text=_format_diff(diff, runtime.ref_manager))
            ]

        elif name == "sdk_diff":
            response = await ui_client.sdk_snapshot()
            if not response.success:
                return _error_result(response)
            data = response.data or {}
            elements = data.get("elements", [])
            diff = runtime.sdk_diff_tracker.update_and_diff(elements)
            if diff is None:
                return _tool_error(
                    "No previous snapshot to diff against. Call sdk_snapshot first."
                )
            return [
                types.TextContent(type="text", text=_format_diff(diff, runtime.ref_manager))
            ]

        # Agent Mode: Annotated Screenshots
        elif name == "ui_annotated_screenshot":
            opts = _build_annotation_options(arguments, runtime.ref_manager)
            # Get full snapshot for element positions + modal/viewport context
            snap_resp = await ui_client.control_snapshot()
            if not snap_resp.success:
                return _tool_error(
                    f"Error getting snapshot: {snap_resp.describe_error()}"
                )
            snap_data = snap_resp.data or {}
            snap_elements = snap_data.get("elements", [])

            # Fetch design data for boxmodel mode
            design_data: list[dict[str, Any]] | None = None
            if opts.mode == "boxmodel":
                design_resp = await ui_client.control_design_snapshot()
                if design_resp.success:
                    design_data = (design_resp.data or {}).get("elements", [])

            # No target: vision/capture captures the runner's own window.
            frame = await _capture_frame(ui_client, None)
            if not isinstance(frame, dict):
                return frame
            return await _annotated_result(
                frame, snap_data, snap_elements, opts, design_data
            )

        elif name == "sdk_annotated_screenshot":
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            opts = _build_annotation_options(arguments, runtime.ref_manager)
            # Get full snapshot
            snap_resp = await ui_client.sdk_snapshot()
            if not snap_resp.success:
                return _tool_error(
                    f"Error getting snapshot: {snap_resp.describe_error()}"
                )
            snap_data = snap_resp.data or {}
            snap_elements = snap_data.get("elements", [])

            # Fetch design data for boxmodel mode
            design_data = None
            if opts.mode == "boxmodel":
                design_resp = await ui_client.sdk_design_snapshot()
                if design_resp.success:
                    design_data = (design_resp.data or {}).get("elements", [])

            frame = await _capture_frame(ui_client, target)
            if not isinstance(frame, dict):
                return frame
            return await _annotated_result(
                frame, snap_data, snap_elements, opts, design_data
            )

        # Element-level screenshots
        elif name in ("ui_element_screenshot", "sdk_element_screenshot"):
            element_id = runtime.ref_manager.resolve(arguments["element_id"])
            padding = arguments.get("padding", 16)
            # Clamped as the annotated tools clamp it.
            scale = max(0.25, min(2.0, float(arguments.get("scale", 1.0))))
            fmt = arguments.get("format", "png")

            is_ui = name == "ui_element_screenshot"
            element_target: str | None = None
            if not is_ui:
                checked = _capture_target(arguments, name)
                if not isinstance(checked, str):
                    return checked
                element_target = checked
            snap_resp = (
                await ui_client.control_snapshot()
                if is_ui
                else await ui_client.sdk_snapshot()
            )
            if not snap_resp.success:
                return _tool_error(
                    f"Error getting snapshot: {snap_resp.describe_error()}"
                )
            el_snap_data = _as_dict(snap_resp.data)
            snap_elements = el_snap_data.get("elements", [])
            target_el = next(
                (e for e in snap_elements if e.get("id") == element_id), None
            )
            if not target_el:
                return _tool_error(f"Element '{element_id}' not found in snapshot.")

            css = _css_viewport(el_snap_data)
            if css is None:
                return _tool_error(
                    f"Element '{element_id}' crop scale UNKNOWN: the snapshot "
                    "reported no viewport, so its CSS rect cannot be placed on "
                    "the captured frame."
                )
            # The ui_ tool captures the runner's own window (no target). The
            # frame is lossless so the crop is not a re-encode of a lossy image,
            # and the crop stays client-side: the runner's own `element` crop
            # resolves ids against ITS window's elements, never a target's, and
            # takes no padding. An over-cap frame is read from the runner cache.
            frame = await _capture_frame(
                ui_client, element_target, contract=_LOSSLESS_CONTRACT
            )
            if not isinstance(frame, dict):
                return frame

            cropped = await asyncio.to_thread(
                crop_to_element,
                frame["base64"],
                target_el,
                css[0],
                css[1],
                padding=padding,
                scale=scale,
                fmt=fmt,
            )
            if not cropped:
                return _tool_error(f"Element '{element_id}' has no bounding rect.")
            # A large element, or a scale above 1, can make the crop itself
            # exceed the bound every returned image keeps.
            shown_crop, crop_note = await asyncio.to_thread(
                _displayable,
                cropped,
                "the crop was taken from the full-resolution frame",
                fmt=fmt,
            )
            crop_result: list[types.TextContent | types.ImageContent] = []
            if crop_note is not None:
                crop_result.append(types.TextContent(type="text", text=crop_note))
            crop_result.append(
                types.ImageContent(
                    type="image",
                    data=shown_crop,
                    mimeType=mime_type_for_format(fmt),
                )
            )
            return crop_result

        # Screenshot baseline management
        elif name == "sdk_screenshot_baseline_save":
            key = arguments["baseline_key"]
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
            if not isinstance(frame, dict):
                return frame
            _, baseline_problem = await _image_problem_off_loop(frame["base64"])
            if baseline_problem is not None:
                return _tool_error(f"Baseline '{key}' not saved: {baseline_problem}")
            runtime.baseline_store.save_baseline(key, base64.b64decode(frame["base64"]))
            return [types.TextContent(type="text", text=f"Baseline saved: '{key}'")]

        elif name == "sdk_screenshot_baseline_list":
            keys = runtime.baseline_store.list_baselines()
            if not keys:
                return [types.TextContent(type="text", text="No baselines saved.")]
            lines = [f"Saved baselines ({len(keys)}):"]
            for k in keys:
                lines.append(f"  - {k}")
            return [types.TextContent(type="text", text="\n".join(lines))]

        elif name == "sdk_screenshot_diff":
            key = arguments["baseline_key"]
            threshold = arguments.get("threshold", 0.01)
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target

            baseline_bytes = runtime.baseline_store.get_baseline(key)
            if baseline_bytes is None:
                return _tool_error(
                    f"No baseline found for '{key}'. Save one first with sdk_screenshot_baseline_save."
                )

            frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
            if not isinstance(frame, dict):
                return frame
            screenshot_b64 = frame["base64"]
            _, diff_problem = await _image_problem_off_loop(screenshot_b64)
            if diff_problem is not None:
                return _tool_error(f"Diff not run: the current frame: {diff_problem}")

            baseline_b64 = base64.b64encode(baseline_bytes).decode()
            result = await asyncio.to_thread(
                diff_screenshots, baseline_b64, screenshot_b64, threshold=threshold
            )

            status: str | None = "PASSED" if result.passed else "FAILED"
            summary = (
                f"Visual diff: {status}\n"
                f"Change: {result.change_percentage}% "
                f"(threshold: {result.threshold_used * 100:.1f}%)\n"
                f"Changed regions: {len(result.changed_regions)}"
            )
            diff_b64, diff_note = await asyncio.to_thread(
                _displayable,
                result.diff_image_b64,
                "the comparison ran at full resolution",
            )
            if diff_note is not None:
                summary += f"\n{diff_note}"

            return [
                types.TextContent(type="text", text=summary),
                types.ImageContent(
                    type="image",
                    data=diff_b64,
                    mimeType="image/png",
                ),
            ]

        # Before/After comparison
        elif name == "sdk_screenshot_before":
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
            if not isinstance(frame, dict):
                return frame
            screenshot_b64 = frame["base64"]
            _, before_problem = await _image_problem_off_loop(screenshot_b64)
            if before_problem is not None:
                return _tool_error(f"'Before' screenshot not saved: {before_problem}")
            runtime.baseline_store.save_before(base64.b64decode(screenshot_b64))
            return [
                types.TextContent(
                    type="text",
                    text="'Before' screenshot captured. Perform your action, then call sdk_screenshot_after.",
                )
            ]

        elif name == "sdk_screenshot_after":
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            layout = arguments.get("layout", "side-by-side")

            before_bytes = runtime.baseline_store.get_before()
            if before_bytes is None:
                return _tool_error(
                    "No 'before' screenshot saved. Call sdk_screenshot_before first."
                )

            frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
            if not isinstance(frame, dict):
                return frame
            screenshot_b64 = frame["base64"]
            _, after_problem = await _image_problem_off_loop(screenshot_b64)
            if after_problem is not None:
                return _tool_error(
                    f"Comparison not run: the 'after' frame: {after_problem}"
                )

            before_b64 = base64.b64encode(before_bytes).decode()

            # Create side-by-side comparison
            comparison_b64 = await asyncio.to_thread(
                create_before_after, before_b64, screenshot_b64, layout=layout
            )

            # Also compute diff
            result = await asyncio.to_thread(
                diff_screenshots, before_b64, screenshot_b64
            )
            summary = (
                f"Before/After comparison ({layout}):\n"
                f"Change: {result.change_percentage}%\n"
                f"Changed regions: {len(result.changed_regions)}"
            )
            comparison_b64, comparison_note = await asyncio.to_thread(
                _displayable, comparison_b64, "the comparison ran at full resolution"
            )
            after_diff_b64, after_diff_note = await asyncio.to_thread(
                _displayable,
                result.diff_image_b64,
                "the comparison ran at full resolution",
            )
            for image_name, image_note in (
                ("comparison", comparison_note),
                ("diff", after_diff_note),
            ):
                if image_note is not None:
                    summary += f"\n[{image_name}] {image_note}"

            runtime.baseline_store.clear_before()

            return [
                types.TextContent(type="text", text=summary),
                types.ImageContent(
                    type="image",
                    data=comparison_b64,
                    mimeType="image/png",
                ),
                types.ImageContent(
                    type="image",
                    data=after_diff_b64,
                    mimeType="image/png",
                ),
            ]

        # Visual Description (D2)
        elif name == "sdk_visual_description":
            snap_resp = await ui_client.sdk_snapshot()
            if not snap_resp.success:
                return _tool_error(
                    f"Error getting snapshot: {snap_resp.describe_error()}"
                )
            snap_data = snap_resp.data or {}
            # None (not []) when the snapshot carried no elements array, so the
            # description says UNKNOWN instead of "0 visible".
            raw_elements = snap_data.get("elements")
            snap_elements = raw_elements if isinstance(raw_elements, list) else None
            description = generate_visual_description(snap_elements, snap_data)
            return [types.TextContent(type="text", text=description)]

        # Delta / Incremental Screenshot (D3)
        elif name == "sdk_screenshot_delta":
            target = _capture_target(arguments, name)
            if not isinstance(target, str):
                return target
            if arguments.get("reset", False):
                await asyncio.to_thread(_reset_delta_locked)

            frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
            if not isinstance(frame, dict):
                return frame
            screenshot_b64 = frame["base64"]

            # Sniffed and fully decoded (decode-only) BEFORE the encoder sees
            # it: bytes that are no image, or a truncated one, are refused with
            # the reason, not handed to the encoder to fail on.
            frame_format, frame_problem = await _image_problem_off_loop(screenshot_b64)
            if frame_format is None:
                return _tool_error(f"Delta frame not used: {frame_problem}")

            delta = await asyncio.to_thread(_encode_delta_locked, screenshot_b64)

            if delta["is_first"]:
                summary = (
                    f"First capture (full image): {delta['image_width']}x{delta['image_height']}px, "
                    f"{delta['total_tiles']} tiles"
                )
                # Only the first frame is returned, so only it is bounded: by
                # its own size, labelled by its own bytes.
                shown_b64, shown_note = await asyncio.to_thread(
                    _displayable,
                    screenshot_b64,
                    "no comparison ran on this first frame; the delta encoder "
                    "keeps it at full resolution for the next call",
                    fmt=frame_format,
                )
                if shown_note is not None:
                    summary += f"\n{shown_note}"
                return [
                    types.TextContent(type="text", text=summary),
                    types.ImageContent(
                        type="image",
                        data=shown_b64,
                        mimeType=mime_type_for_format(frame_format),
                    ),
                ]
            else:
                ratio_pct = round(delta["change_ratio"] * 100, 1)
                summary = (
                    f"Delta: {delta['changed_count']}/{delta['total_tiles']} tiles changed "
                    f"({ratio_pct}%)"
                )
                if delta["changed_count"] == 0:
                    return [
                        types.TextContent(
                            type="text", text=f"{summary}\nNo visual changes detected."
                        )
                    ]
                else:
                    # Return summary + changed tile details as JSON
                    tile_summary = json.dumps(
                        {
                            "changed_count": delta["changed_count"],
                            "total_tiles": delta["total_tiles"],
                            "change_ratio": delta["change_ratio"],
                            "tiles": [
                                {"x": t["x"], "y": t["y"], "w": t["w"], "h": t["h"]}
                                for t in delta["changed_tiles"]
                            ],
                        },
                        indent=2,
                    )
                    return [
                        types.TextContent(
                            type="text", text=f"{summary}\n{tile_summary}"
                        )
                    ]
        else:
            return _tool_error(f"Unknown tool: {name}")

    except Exception as e:
        logger.exception(f"Error calling tool {name}")
        return _tool_error(f"Error: {str(e)}")


def _build_annotation_options(
    arguments: dict[str, Any], rm: RefManager
) -> AnnotationOptions:
    """Build AnnotationOptions from MCP tool arguments."""
    highlight = arguments.get("highlight_elements")
    if highlight:
        highlight = [rm.resolve(eid) for eid in highlight]
    scale = arguments.get("scale", 1.0)
    scale = max(0.25, min(2.0, float(scale)))
    quality = arguments.get("quality", 85)
    quality = max(1, min(100, int(quality)))
    return AnnotationOptions(
        mode=arguments.get("mode", "interactive"),
        highlight_elements=highlight,
        crop=arguments.get("crop", "full"),
        scale=scale,
        format=arguments.get("format", "png"),
        quality=quality,
    )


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
