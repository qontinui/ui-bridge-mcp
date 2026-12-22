"""The SDK named-action family: running a registered action, or a list of steps.

``sdk_component_action`` and ``sdk_element_action`` run one named action on a
component or element of the connected SDK app and quote its own result;
``sdk_control_batch`` runs a list of steps in one request and reports each
step. Split from ``sdk_elements`` (the per-verb element tools) because these
three share the report renderers below and nothing else does.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from .. import runtime
from ..agent_view import format_action_error_info
from ..client import (
    FIELD_LIMIT,
    UIBridgeClient,
    UIBridgeResponse,
    _finite_ms,
    _step_wait_source,
)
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
# code and error, an effect verification's outcome, cause and coverage, a wait's
# outcome, a count and a duration all arrive from the app, so each is bounded and
# set on ONE line:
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
# code and timing are on the step's own line, and its effect verification and its
# wait (when one was asked for) are lines of their own.
_STEP_BOOKKEEPING = frozenset(
    {
        "success",
        "error",
        "code",
        "durationMs",
        "timestamp",
        "requestId",
        "effectVerification",
        "idleWaitMs",
        "idleWaitOutcome",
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


def _idle_wait_line(data: Any) -> str:
    """One line for the wait after an action: how long it took and how it ended.

    An app that waited answers ``idleWaitMs``, and from ui-bridge 0.89.0
    ``idleWaitOutcome`` beside it (``IdleWaitOutcome`` in ui-bridge
    ``control/types.ts``; the ``wait_after`` description defines its words). The
    outcome is quoted as the app sent it, bounded, whether or not the word is
    known here. One that is absent, empty or not a string is UNKNOWN and is
    never inferred from the duration. No outcome is a failure: the action had
    succeeded before the wait began, so the line sits beside the success.

    An answer with no ``idleWaitMs`` does not say the app waited: an app
    predating the wait on this door ignores ``waitAfter`` and answers at once.
    Whether it waited is then UNKNOWN, never a settle. From 0.89.0 the app sends
    both fields or neither. An answer that breaks that is still reported as sent:
    an outcome beside no usable duration is quoted, and a duration that is no
    measurement is not called missing.
    """
    answer = as_dict(data)
    sent = answer.get("idleWaitMs")
    waited = _duration(sent)
    outcome = answer.get("idleWaitOutcome")
    named = _shown(outcome) if isinstance(outcome, str) and outcome.strip() else None
    if waited is None:
        if named is not None:
            return f"Wait after the action: duration UNKNOWN, outcome: {named}."
        if sent is not None:
            return (
                "Wait after the action: UNKNOWN. The idleWaitMs the app sent is "
                "not a duration, and it did not say how the wait ended."
            )
        return (
            "Wait after the action: UNKNOWN. The app reported no idleWaitMs, so "
            "it may not have waited (an app on a ui-bridge release without "
            "waitAfter on this door ignores it)."
        )
    if named is None:
        return (
            f"Wait after the action: {waited}, outcome UNKNOWN (the app did not "
            "say how the wait ended; ui-bridge releases before 0.89.0 do not)."
        )
    return f"Wait after the action: {waited}, outcome: {named}."


def _component_action_result(
    component_id: str, action_id: str, data: Any, wait_after: Any = None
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
    if wait_after is not None:
        reply += "\n" + _idle_wait_line(response)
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


def _step_waited(step: dict[str, Any], sent: list[Any]) -> bool:
    """Whether a batch step's entry gets a line for the wait after its action.

    It does when the app answered either wait field, and when the step succeeded
    and asked for a wait, so an app that ignored the request reads UNKNOWN. A
    failed step's action started no wait. The step that was sent is the one the
    entry's ``index`` names; an ``index`` that names none leaves only the
    answer's own fields to go by.
    """
    data = as_dict(step.get("data"))
    if data.get("idleWaitMs") is not None or data.get("idleWaitOutcome") is not None:
        return True
    index = step.get("index")
    if (
        step.get("success") is not True
        or not isinstance(index, int)
        or isinstance(index, bool)
        or not 0 <= index < len(sent)
    ):
        return False
    return _step_wait_source(sent[index]).get("waitAfter") is not None


def _batch_step_lines(entry: Any, sent: list[Any]) -> list[str]:
    """One batch step's line, and the answer it quotes.

    The line is built from the app's own scalars, every one bounded and kept to
    one line (``_shown``), so a step is one line however its label reads.
    ``sent`` is the steps the request carried, which say whether this one asked
    for a wait.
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
    if _step_waited(step, sent):
        lines.append(f"      {_idle_wait_line(data)}")
    return lines


def _batch_report(batch: dict[str, Any], sent: list[Any]) -> str:
    """A batch's verdict line, then one entry per step that ran, in order.

    At most one entry more than ``sent``, the steps the request carried, is
    rendered: an app answers one entry per step that ran, so more than that is
    the app's own excess, and the one extra shows that it is there. The rest is
    one line saying how many were not shown.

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
    shown = len(sent) + 1
    for entry in entries[:shown]:
        lines.extend(_batch_step_lines(entry, sent))
    if len(entries) > shown:
        lines.append(f"  [{len(entries) - shown} more entries not shown]")
    skipped = batch.get("skippedCount")
    if is_number(skipped) and skipped > 0:
        lines.append(
            f"  {_count(skipped)} step(s) not run: an earlier step failed and "
            "stop_on_error stopped the batch."
        )
    return "\n".join(lines)


def _batch_result(data: Any, sent: list[Any]) -> ToolResult:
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


def _batch_failure_text(response: UIBridgeResponse, sent: list[Any]) -> str:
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


# The wait after an action, as sdk_component_action and sdk_element_action take
# it. The app reads it on both doors (ui-bridge ``control/wait-after.ts``):
# ``waitAfter`` names what must go idle, and the two modifiers are read only
# beside it. 29000 is the wire doors' bound (``MAX_ACTION_WAIT_TIMEOUT_MS``).
# ``wait_after`` is an ``anyOf`` on purpose: the app takes three shapes (a signal
# name or 'idle', a list of names, an indicator object), and a single type
# would let a client send a shape the app refuses only after the call.
WAIT_AFTER_PROPERTIES: dict[str, Any] = {
    "wait_after": {
        "anyOf": [
            {"type": "string", "minLength": 1},
            {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
            },
            {
                "type": "object",
                "properties": {
                    "indicator": {"type": "string", "minLength": 1}
                },
                "required": ["indicator"],
                "additionalProperties": False,
            },
        ],
        "description": (
            "Once the action has succeeded, wait until this is idle "
            "before answering: 'idle' (every idle signal), one "
            "signal name ('network', 'dom', ...), a list of signal "
            "names, or {\"indicator\": \"<css selector>\"} (wait "
            "for that element to go away). The answer then carries "
            "idleWaitMs, how long it waited, and idleWaitOutcome, how "
            "the wait ended: 'settled' (it went idle), 'timed_out' "
            "(wait_after_timeout ran out), 'target_gone' (the one "
            "signal waited on went away), 'detector_disposed' (the "
            "app's idle detector was destroyed during the wait) or "
            "'budget_exhausted' (the call's time budget cut the wait "
            "short). None of them is a failure: the action succeeded. "
            "Omitted: no wait. An app on a ui-bridge release before "
            "0.89.0 does not say how the wait ended, and the reply "
            "says the outcome is UNKNOWN; one without the wait on this "
            "door ignores it and answers without waiting, and the "
            "reply says the wait is UNKNOWN."
        ),
    },
    "wait_after_timeout": {
        "type": "number",
        "minimum": 0,
        "maximum": 29000,
        "description": (
            "The longest the wait after the action may run, in "
            "milliseconds. Omitted: the app's default, 10000. At most "
            "29000, the app's bound for one wait. Read only beside "
            "wait_after. The action and the wait share the runner's "
            "30 second budget for one call to an app: past it the call "
            "fails with a timeout while the app may still be running "
            "it, so its outcome is UNKNOWN, not failed."
        ),
    },
    "wait_after_min_stable": {
        "type": "number",
        "minimum": 0,
        "description": (
            "How long idle must hold before the wait ends, in "
            "milliseconds. Omitted: the app's default, 300. Read "
            "only beside wait_after."
        ),
    },
}


TOOLS: tuple[types.Tool, ...] = (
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
                **WAIT_AFTER_PROPERTIES,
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
                **WAIT_AFTER_PROPERTIES,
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
after 30 seconds. The waits, the time each componentAction step is given
(its timeoutMs), and each step's wait after its action (waitAfterTimeout,
10 seconds when waitAfter is sent without one) count toward it. A batch
still running then fails with a timeout error while the app may keep
running its steps, so their outcome is UNKNOWN, not failed: keep a batch's
planned time well under 30 seconds.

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
names: params, verifyEffect (not verify_effect), timeoutMs (not
timeout_ms), waitAfter, waitAfterTimeout, waitAfterMinStable (not
wait_after, ...) and requestId. An action step takes the same three wait
fields inside its request. A componentAction step's entry carries the action's
own answer (result, effectVerification), and an action the app refuses fails
the batch exactly as a failed action step does. A step of either kind that is
sent with waitAfter and succeeds reports its wait on its entry: how long it took
and how it ended (sdk_component_action's wait_after defines the outcomes). A
step runs in the tab its batch was sent to, so a componentAction step that
carries tabId or targetTabId as a key of its own, with any value, is refused as
that step and runs nothing.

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
                            "waitAfter": {
                                "description": (
                                    "componentAction step: wait until this is "
                                    "idle after the action, as "
                                    "sdk_component_action's wait_after reads it "
                                    "(an action step puts it in its request)"
                                ),
                            },
                            "waitAfterTimeout": {
                                "type": "number",
                                "description": (
                                    "componentAction step: the longest the wait "
                                    "after the action may run, in milliseconds "
                                    "(10000 when omitted beside waitAfter; it "
                                    "counts toward the runner's 30 seconds)"
                                ),
                            },
                            "waitAfterMinStable": {
                                "type": "number",
                                "description": (
                                    "componentAction step: how long idle must "
                                    "hold, in milliseconds (300 when omitted)"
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
        wait_after=arguments.get("wait_after"),
        wait_after_timeout=arguments.get("wait_after_timeout"),
        wait_after_min_stable=arguments.get("wait_after_min_stable"),
        app_id=app_id,
    )
    if not response.success:
        return error_result(response)
    return _component_action_result(
        component_id, action_id, response.data, arguments.get("wait_after")
    )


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
        element_id,
        action,
        arguments.get("params"),
        wait_after=arguments.get("wait_after"),
        wait_after_timeout=arguments.get("wait_after_timeout"),
        wait_after_min_stable=arguments.get("wait_after_min_stable"),
    )
    if not response.success:
        return error_result(response)
    msg = f"Executed action '{action}' on element: {element_id}"
    msg += _result_block(as_dict(response.data).get("result"))
    if arguments.get("wait_after") is not None:
        msg += "\n" + _idle_wait_line(response.data)
    msg += format_action_error_info(response.data, bounded=True)
    return [types.TextContent(type="text", text=msg)]


async def _sdk_control_batch(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    sent = arguments["steps"]
    response = await ui_client.sdk_control_batch(sent, arguments.get("stop_on_error"))
    if not response.success:
        return tool_error(_batch_failure_text(response, sent))
    return _batch_result(response.data, sent)


FAMILY = Family(
    "sdk_actions",
    tools=TOOLS,
    handlers={
        "sdk_component_action": _sdk_component_action,
        "sdk_element_action": _sdk_element_action,
        "sdk_control_batch": _sdk_control_batch,
    },
)
