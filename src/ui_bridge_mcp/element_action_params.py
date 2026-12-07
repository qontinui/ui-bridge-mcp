"""The arguments an element action carries in ``params``, and which verb reads which.

This module exists because ``server.py`` is far past the size where a new family
of arguments belongs in it (plan
2026-12-06-ui-bridge-mcp-cannot-send-a-positioned-click, D4). It holds:

- the pointer arguments (``position``, ``click_count``, ``hold_duration``):
  which SDK verb reads which (``POINTER_ARGS``), their wire keys, their schemas,
  the per-verb params builder with its refusal, and the reply suffix;
- the built-in action roster and the ``value`` key that execute-with-diff reads,
  and ``element_action_params``, which builds ``elementAction.params`` from
  ``value`` and the pointer arguments together;
- the drag point arguments (``source_offset``, ``target_offset``,
  ``target_position``) and their builder.

``server.py`` composes these into its tool schemas and handlers, as it composes
``journey.FILTER_ARGS``.

A pointer argument is sent only to a verb that reads it. Given to a verb that
does not, it is refused with nothing sent: an ignored parameter would be a
silent no-op reported as success.
"""

from __future__ import annotations

import json
from typing import Any

# -----------------------------------------------------------------------------
# Pointer arguments
# -----------------------------------------------------------------------------

# Each SDK verb that reads a pointer argument, mapped to the MCP argument names
# it reads. Read from the ui-bridge SDK half of this change (plan
# 2026-12-06-ui-bridge-positioned-click-never-reaches-a-canvas-handler, commit
# 74ccc51b: ``control/pointer-input.ts`` ``primaryClick`` and the executor's
# performClick / performDoubleClick / performHoverClick / performForcedHover /
# performRightClick / performMiddleClick), which is not yet on ui-bridge main;
# the built-in roster below is read from ui-bridge main c4d413bb (0.77.0). On
# 0.77.0 only the right and middle clicks honour the point, and a click's press
# and release do; count, hold and a hover's point are ignored, never refused
# (SDK_NOTE). click,
# doubleClick and hoverClick share one primary-click sequence that reads the
# point, the count and the hold; doubleClick forces the count to 2. The right
# and middle clicks and hover read the point only.
POINTER_ARGS: dict[str, tuple[str, ...]] = {
    "click": ("position", "click_count", "hold_duration"),
    "hoverClick": ("position", "click_count", "hold_duration"),
    "doubleClick": ("position", "hold_duration"),
    "rightClick": ("position",),
    "middleClick": ("position",),
    "hover": ("position",),
}

# The MCP argument name -> the ``params`` key it is sent under.
WIRE_KEYS: dict[str, str] = {
    "position": "position",
    "click_count": "clickCount",
    "hold_duration": "holdDuration",
}

# What a per-verb tool's ``position`` description says the point is for.
_POINT_PURPOSE: dict[str, str] = {
    "click": "to click",
    "hoverClick": "to hover and click",
    "doubleClick": "to double-click",
    "rightClick": "to right-click",
    "middleClick": "to middle-click",
    "hover": "to hover over",
}


# Appended to every pointer argument's description except a per-verb point in
# _POINT_HONOURED_TODAY: an older SDK accepts the argument without refusing it,
# so a caller must not read success as landing.
SDK_NOTE = (
    " Honoured from the ui-bridge SDK release with positioned primary clicks "
    "(planned as 0.78.0); an older SDK accepts it without refusing and may not "
    "act on it, so the reply names what was sent, not where it landed."
)


def _point_schema(description: str) -> dict[str, Any]:
    """An ``{x, y}`` point: two numbers, both required, nothing else."""
    return {
        "type": "object",
        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["x", "y"],
        "additionalProperties": False,
        "description": description,
    }


# The verbs whose point today's SDK (0.77.0) already honours, so their
# per-verb position carries no SDK_NOTE.
_POINT_HONOURED_TODAY = frozenset({"rightClick", "middleClick"})


# What execute-with-diff's position says before SDK_NOTE: the note does not
# apply to the verbs today's SDK already honours. Built from
# _POINT_HONOURED_TODAY, so middleClick (which has no per-verb tool) still
# shows up in a schema and a change to the set changes this sentence.
def _honoured_today_sentence(verbs: frozenset[str]) -> str:
    if not verbs:
        return "For the built-ins:"
    verb_form = "honours" if len(verbs) == 1 else "honour"
    return (
        " and ".join(sorted(verbs))
        + f" already {verb_form} it on today's SDK; for the other built-ins:"
    )


EXECUTE_WITH_DIFF_POINT_HONOURED_TODAY = _honoured_today_sentence(
    _POINT_HONOURED_TODAY
)


def _position_description(purpose: str, *, note: bool = True) -> str:
    return (
        f"The point on the element {purpose}, in CSS px from the element's "
        "border-box top-left corner: x to the right, y down. Element-relative, "
        "not viewport or screenshot coordinates. Omit it to aim at the "
        "element's centre. Sent unchanged as params.position."
        + (SDK_NOTE if note else "")
    )


CLICK_COUNT_DESCRIPTION = (
    "How many clicks to send at the point, each a press, a release and a click, "
    "with the clicks' detail counting 1..n; a dblclick follows the second "
    "click, as a browser sends it. Default 1. Sent as params.clickCount. click "
    "with click_count 2 sends the same events as the double-click action."
)

HOLD_DURATION_DESCRIPTION = (
    "Milliseconds each press is held before its release. Default 0 (no hold). "
    "Sent as params.holdDuration."
)


def _verbs_reading(arg: str) -> list[str]:
    """The verbs that read ``arg``, in ``POINTER_ARGS`` order."""
    return [verb for verb, args in POINTER_ARGS.items() if arg in args]


def _arg_schema(arg: str, verb: str | None) -> dict[str, Any]:
    """``arg``'s schema: per-verb when ``verb`` is given, else execute-with-diff."""
    if arg == "position":
        if verb is not None:
            return _point_schema(
                _position_description(
                    _POINT_PURPOSE[verb], note=verb not in _POINT_HONOURED_TODAY
                )
            )
        return _point_schema(
            _position_description("to act at", note=False)
            + " Read by click, hoverClick, doubleClick, rightClick, middleClick "
            "and hover. Refused on every other built-in action (scroll's own "
            "params.position is a scroll target, which this argument never "
            "sets). Passed through to a registered custom action. "
            + EXECUTE_WITH_DIFF_POINT_HONOURED_TODAY
            + SDK_NOTE
        )
    if arg == "click_count":
        description = CLICK_COUNT_DESCRIPTION
        if verb is None:
            description += (
                " Read by click and hoverClick (doubleClick always sends 2). "
                "Refused on every other built-in."
            )
        return {"type": "integer", "minimum": 1, "description": description + SDK_NOTE}
    if arg == "hold_duration":
        description = HOLD_DURATION_DESCRIPTION
        if verb is None:
            description += (
                " Read by click, hoverClick and doubleClick. Refused on every "
                "other built-in."
            )
        return {"type": "integer", "minimum": 0, "description": description + SDK_NOTE}
    raise KeyError(arg)


def pointer_properties(verb: str) -> dict[str, Any]:
    """The schema properties for a per-verb tool of ``verb``: exactly its args."""
    return {arg: _arg_schema(arg, verb) for arg in POINTER_ARGS[verb]}


def execute_with_diff_pointer_properties() -> dict[str, Any]:
    """The pointer schema properties for execute-with-diff, which takes any verb."""
    return {arg: _arg_schema(arg, None) for arg in WIRE_KEYS}


def _not_read_message(arg: str, verb: str) -> str:
    readers = ", ".join(_verbs_reading(arg))
    return (
        f"'{arg}' is not read by the {verb!r} action; it is read by {readers}. "
        f"Nothing was sent. Drop '{arg}' for this action."
    )


def pointer_params(verb: str, arguments: dict[str, Any]) -> dict[str, Any] | str:
    """The wire ``params`` for a per-verb tool call, or a refusal message.

    Only the pointer arguments that were given are sent, under their wire keys,
    with ``position`` passed through unchanged. A pointer argument ``verb``
    does not read is refused, naming the argument, the verb and the verbs that
    read it.
    """
    params: dict[str, Any] = {}
    for arg, key in WIRE_KEYS.items():
        if arguments.get(arg) is None:
            continue
        if arg not in POINTER_ARGS[verb]:
            return _not_read_message(arg, verb)
        params[key] = arguments[arg]
    return params


def describe_sent(params: dict[str, Any]) -> str:
    """The reply suffix naming what was sent, keys sorted; empty when nothing was.

    The tool cannot observe where the click landed, so the reply names what it
    sent, which is the state it knows.
    """
    if not params:
        return ""
    return f"; sent params {json.dumps(params, sort_keys=True)}"


# -----------------------------------------------------------------------------
# The built-in roster and execute-with-diff's elementAction.params
# -----------------------------------------------------------------------------


def element_action_value_key(action: str) -> str:
    """The ``elementAction.params`` key an action's value travels under.

    ``ActionWithDiffRequest.elementAction`` is ``{elementId, action, params?}``
    and only ``params`` reaches the action. ``type`` reads ``params.text``
    (``control/types.ts`` ``TypeAction``; the relay spreads params into its
    request and reads ``request.text``); ``setValue`` and ``select`` read
    ``params.value`` (``action-executor.ts`` performSetValue, ``SelectAction``).
    Any other name (a registered custom action, which receives the whole
    params object) gets ``params.value``.
    """
    return "text" if action == "type" else "value"


# The built-in element actions that take this tool's ``value`` (see
# ``element_action_value_key``).
VALUE_ACTIONS: tuple[str, ...] = ("type", "setValue", "select")

# The SDK's built-in element actions that read NO value: the built-in switch in
# ui-bridge ``control/action-executor.ts`` performAction, minus VALUE_ACTIONS.
# A ``value`` on one of these is refused rather than sent where the built-in
# never reads it (a silent no-op reported as success). Any other name is a
# registered custom action, which receives the whole params object, so its
# value is passed through as ``params.value``. The pointer arguments are
# refused on every built-in (this roster plus VALUE_ACTIONS) that does not read
# them, by the same rule.
#
# An element may register a custom action under a built-in name, and its
# handler then runs instead of the built-in. These names are still refused,
# and the error says the refusal is about the built-in: this tool can only send
# ``params.value``, and it cannot send what the fleet's overrides of built-ins
# read (qontinui-runner origin/main 8dfed17e809b). The runner terminal's
# ``sendKeys`` (``TerminalInstance.tsx`` and ``TerminalBridgeProxies.tsx``) is
# wrapped in ``guardedHandler(id, SEND_KEYS_SCHEMA, ...)``
# (``src/lib/ui-bridge/guardedHandler.ts``), so a ``{value}`` bag is refused
# first as ``ACTION_PARAMS_INVALID: sendKeys: takes no argument named "value"``;
# an empty bag then fails its own ``'keys' is required`` check
# (``terminalKeySequence.ts``). The proxies' ``focus`` and ``blur``
# (``TerminalBridgeProxies.tsx``) always refuse (no mounted view). Passing the
# value through would reach a handler that refuses it, so the tool refuses it
# first with a message that says why.
BUILTIN_ACTIONS_WITHOUT_VALUE: frozenset[str] = frozenset(
    {
        "click",
        "hoverClick",
        "doubleClick",
        "rightClick",
        "middleClick",
        "sendKeys",
        "clear",
        "focus",
        "blur",
        "hover",
        "unhover",
        "scroll",
        "scrollIntoView",
        "check",
        "uncheck",
        "toggle",
        "drag",
        "autocomplete",
        "submit",
        "reset",
    }
)

BUILTIN_ACTIONS: frozenset[str] = BUILTIN_ACTIONS_WITHOUT_VALUE | frozenset(
    VALUE_ACTIONS
)


def element_action_params(
    action: str, arguments: dict[str, Any]
) -> dict[str, Any] | str:
    """execute-with-diff's ``elementAction.params``, or a refusal message.

    ``value`` and each pointer argument are sent under their wire keys when the
    action reads them, refused with nothing sent when the action is a built-in
    that does not, and passed through when the action is not a built-in (a
    registered custom action receives the whole params object). They merge
    into one dict; an empty dict means no ``params``.
    """
    params: dict[str, Any] = {}
    value = arguments.get("value")
    if value is not None:
        if action in BUILTIN_ACTIONS_WITHOUT_VALUE:
            return (
                f"'value' is not read by the built-in {action!r} "
                f"action; of the built-ins only {', '.join(VALUE_ACTIONS)} take "
                "a value. A custom action registered under this name would also "
                "receive only params.value from this tool. Drop 'value' for "
                "this action."
            )
        params[element_action_value_key(action)] = value
    for arg, key in WIRE_KEYS.items():
        if arguments.get(arg) is None:
            continue
        if action in BUILTIN_ACTIONS and arg not in POINTER_ARGS.get(action, ()):
            readers = ", ".join(_verbs_reading(arg))
            return (
                f"'{arg}' is not read by the built-in {action!r} action; of the "
                f"built-ins only {readers} read it. Nothing was sent. Drop "
                f"'{arg}' for this action."
            )
        params[key] = arguments[arg]
    return params


# -----------------------------------------------------------------------------
# Drag points
# -----------------------------------------------------------------------------

# The drag tools' point arguments -> their ``DragAction`` wire keys
# (ui-bridge ``control/types.ts`` DragAction, read by
# ``control/drag-sequence.ts``).
DRAG_WIRE_KEYS: dict[str, str] = {
    "source_offset": "sourceOffset",
    "target_offset": "targetOffset",
    "target_position": "targetPosition",
}

DRAG_POINT_PROPERTIES: dict[str, Any] = {
    "source_offset": _point_schema(
        "The point on the source element to press at, in CSS px from the source "
        "element's border-box top-left corner: x to the right, y down. Omit it "
        "to press at the source element's centre. Sent unchanged as "
        "params.sourceOffset."
    ),
    "target_offset": _point_schema(
        "The point on the target element to release at, in CSS px from the "
        "target element's border-box top-left corner: x to the right, y down. "
        "Omit it to release at the target element's centre. Only with "
        "target_element_id. Sent unchanged as params.targetOffset."
    ),
    "target_position": _point_schema(
        "The point to release at, in client (viewport) CSS px: x from the "
        "viewport's left edge, y from its top. An alternative to "
        "target_element_id: give exactly one of the two. Sent unchanged as "
        "params.targetPosition."
    ),
}


def drag_point_params(arguments: dict[str, Any]) -> dict[str, Any] | str:
    """A drag's point ``params``, or a refusal message.

    Exactly one of ``target_element_id`` and ``target_position`` is required;
    both or neither is refused. ``target_offset`` is relative to the target
    element, so it is refused with ``target_position``, where the SDK ignores it.
    """
    has_target = arguments.get("target_element_id") is not None
    has_position = arguments.get("target_position") is not None
    if has_target == has_position:
        which = "both were given" if has_target else "neither was given"
        return (
            "Give exactly one of 'target_element_id' and 'target_position'; "
            f"{which}. Nothing was sent."
        )
    if has_position and arguments.get("target_offset") is not None:
        return (
            "'target_offset' is relative to the target element, so it is not "
            "read with 'target_position'. Nothing was sent. Drop "
            "'target_offset', or give 'target_element_id' instead."
        )
    return {
        key: arguments[arg]
        for arg, key in DRAG_WIRE_KEYS.items()
        if arguments.get(arg) is not None
    }
