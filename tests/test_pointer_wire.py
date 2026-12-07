"""The click and hover tools send a point, and execute-with-diff and drag do too.

Plan 2026-12-06-ui-bridge-mcp-cannot-send-a-positioned-click. Every test drives
a tool through a real MCP client session against a fake runner, so MCP input
validation runs and the assertion is on the exact bytes the tool sends.

This file deliberately imports nothing from ``element_action_params``: run
against a ``master`` export (which has no such module), each test fails on its
own assertion rather than at import. The tables below are literals for the same
reason, and because a test that read the code's own table would agree with it
whatever it said.
"""

from __future__ import annotations

from typing import Any

import pytest

import ui_bridge_mcp.server as server_mod

from .mcp_session import FakeRunner, answering, call, install, text

CONTROL = "/ui-bridge/control/element/{}/action"
SDK = "/ui-bridge/sdk/element/{}/action"

# tool -> (route template, SDK verb, the reply's past tense)
CLICK_AND_HOVER_TOOLS: dict[str, tuple[str, str, str]] = {
    "ui_click": (CONTROL, "click", "Clicked"),
    "ui_hover": (CONTROL, "hover", "Hovered"),
    "ui_double_click": (CONTROL, "doubleClick", "Double-clicked"),
    "ui_right_click": (CONTROL, "rightClick", "Right-clicked"),
    "sdk_click": (SDK, "click", "Clicked"),
    "sdk_hover": (SDK, "hover", "Hovered"),
    "sdk_double_click": (SDK, "doubleClick", "Double-clicked"),
    "sdk_right_click": (SDK, "rightClick", "Right-clicked"),
}
EIGHT = sorted(CLICK_AND_HOVER_TOOLS)

# The plan's D2 table: each verb -> the MCP arguments it reads.
VERB_ARGS: dict[str, set[str]] = {
    "click": {"position", "click_count", "hold_duration"},
    "hoverClick": {"position", "click_count", "hold_duration"},
    "doubleClick": {"position", "hold_duration"},
    "rightClick": {"position"},
    "middleClick": {"position"},
    "hover": {"position"},
}
POINTER_ARG_NAMES = ("position", "click_count", "hold_duration")

POINT = {"x": 12.5, "y": 40}
ELEMENT = "canvas"
OK: dict[str, Any] = {"success": True, "data": {}}


def _route(tool: str, element_id: str = ELEMENT) -> str:
    return CLICK_AND_HOVER_TOOLS[tool][0].format(element_id)


def _runner(monkeypatch: pytest.MonkeyPatch, tool: str) -> FakeRunner:
    return answering(monkeypatch, {_route(tool): OK})


def _all_bodies(runner: FakeRunner) -> list[Any]:
    return [body for (_method, _path, body) in runner.requests]


def _schema(tool: str) -> dict[str, Any]:
    (found,) = [t for t in server_mod.TOOLS if t.name == tool]
    schema: dict[str, Any] = found.inputSchema
    return schema


# =============================================================================
# Phase 1: the eight click and hover tools
# =============================================================================


@pytest.mark.parametrize("tool", EIGHT)
def test_each_click_and_hover_tool_sends_position_as_params_position(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, "position": {"x": 12.5, "y": 40}})
    assert result.isError is False, text(result)
    verb = CLICK_AND_HOVER_TOOLS[tool][1]
    assert runner.bodies(_route(tool)) == [
        {"action": verb, "params": {"position": {"x": 12.5, "y": 40}}}
    ]


@pytest.mark.parametrize("tool", EIGHT)
def test_without_a_position_the_body_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT})
    assert result.isError is False, text(result)
    verb = CLICK_AND_HOVER_TOOLS[tool][1]
    assert runner.bodies(_route(tool)) == [{"action": verb}]


@pytest.mark.parametrize("tool", ["ui_click", "sdk_click"])
@pytest.mark.parametrize(
    ("arguments", "params"),
    [
        ({"click_count": 3}, {"clickCount": 3}),
        ({"hold_duration": 150}, {"holdDuration": 150}),
        (
            {"click_count": 3, "hold_duration": 150},
            {"clickCount": 3, "holdDuration": 150},
        ),
        (
            {"click_count": 3, "hold_duration": 150, "position": POINT},
            {"clickCount": 3, "holdDuration": 150, "position": POINT},
        ),
        ({"click_count": 1}, {"clickCount": 1}),
        ({"hold_duration": 0}, {"holdDuration": 0}),
    ],
)
def test_click_tools_send_count_and_hold(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, Any],
    params: dict[str, Any],
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, **arguments})
    assert result.isError is False, text(result)
    assert runner.bodies(_route(tool)) == [{"action": "click", "params": params}]


@pytest.mark.parametrize("tool", ["ui_double_click", "sdk_double_click"])
@pytest.mark.parametrize(
    ("arguments", "params"),
    [
        ({"hold_duration": 150}, {"holdDuration": 150}),
        (
            {"hold_duration": 150, "position": POINT},
            {"holdDuration": 150, "position": POINT},
        ),
        ({"hold_duration": 0}, {"holdDuration": 0}),
    ],
)
def test_double_click_tools_send_hold(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, Any],
    params: dict[str, Any],
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, **arguments})
    assert result.isError is False, text(result)
    assert runner.bodies(_route(tool)) == [
        {"action": "doubleClick", "params": params}
    ]


UNREAD: list[tuple[str, str, Any, str]] = [
    # (tool, argument, its value, the verbs that read it, as the message names them)
    ("ui_double_click", "click_count", 3, "click, hoverClick"),
    ("sdk_double_click", "click_count", 3, "click, hoverClick"),
    ("ui_right_click", "click_count", 3, "click, hoverClick"),
    ("sdk_right_click", "click_count", 3, "click, hoverClick"),
    ("ui_hover", "click_count", 3, "click, hoverClick"),
    ("sdk_hover", "click_count", 3, "click, hoverClick"),
    ("ui_right_click", "hold_duration", 150, "click, hoverClick, doubleClick"),
    ("sdk_right_click", "hold_duration", 150, "click, hoverClick, doubleClick"),
    ("ui_hover", "hold_duration", 150, "click, hoverClick, doubleClick"),
    ("sdk_hover", "hold_duration", 150, "click, hoverClick, doubleClick"),
]


@pytest.mark.parametrize(("tool", "arg", "value", "readers"), UNREAD)
def test_an_argument_the_verb_does_not_read_is_refused(
    monkeypatch: pytest.MonkeyPatch, tool: str, arg: str, value: Any, readers: str
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, arg: value, "position": POINT})
    assert result.isError is True
    out = text(result)
    verb = CLICK_AND_HOVER_TOOLS[tool][1]
    assert f"'{arg}' is not read by the {verb!r} action" in out
    assert f"it is read by {readers}." in out
    assert _all_bodies(runner) == []


@pytest.mark.parametrize("tool", EIGHT)
@pytest.mark.parametrize(
    "bad",
    [{"x": 1}, {"x": "1", "y": 2}, {"x": 1, "y": 2, "z": 3}, None],
    ids=["no-y", "string-x", "extra-z", "null"],
)
def test_a_malformed_position_is_refused_by_input_validation(
    monkeypatch: pytest.MonkeyPatch, tool: str, bad: Any
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, "position": bad})
    assert result.isError is True
    assert "Input validation error" in text(result)
    assert _all_bodies(runner) == []


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("ui_click", {"click_count": 0}),
        ("sdk_click", {"click_count": 0}),
        ("ui_click", {"click_count": 1.5}),
        ("sdk_click", {"click_count": 1.5}),
        ("ui_click", {"hold_duration": -1}),
        ("sdk_click", {"hold_duration": -1}),
        ("ui_double_click", {"hold_duration": -1}),
        ("sdk_double_click", {"hold_duration": -1}),
    ],
)
def test_count_and_hold_out_of_bounds_are_refused_by_input_validation(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]
) -> None:
    runner = _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, **arguments})
    assert result.isError is True
    assert "Input validation error" in text(result)
    assert _all_bodies(runner) == []


@pytest.mark.parametrize("tool", EIGHT)
def test_the_reply_is_unchanged_when_nothing_was_sent(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT})
    past = CLICK_AND_HOVER_TOOLS[tool][2]
    assert text(result) == f"{past} element: {ELEMENT}"


@pytest.mark.parametrize("tool", EIGHT)
def test_the_reply_names_what_was_sent(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _runner(monkeypatch, tool)
    result = call(tool, {"element_id": ELEMENT, "position": POINT})
    past = CLICK_AND_HOVER_TOOLS[tool][2]
    assert text(result) == (
        f'{past} element: {ELEMENT}; sent params {{"position": {{"x": 12.5, "y": 40}}}}'
    )


@pytest.mark.parametrize("tool", ["ui_click", "sdk_click"])
def test_the_reply_sorts_the_sent_keys(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _runner(monkeypatch, tool)
    result = call(
        tool,
        {"element_id": ELEMENT, "position": POINT, "hold_duration": 5, "click_count": 2},
    )
    assert text(result) == (
        f"Clicked element: {ELEMENT}; sent params "
        '{"clickCount": 2, "holdDuration": 5, "position": {"x": 12.5, "y": 40}}'
    )


@pytest.mark.parametrize("tool", EIGHT)
def test_the_sent_suffix_precedes_the_error_block(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    error_diff = {
        "newErrors": [{"severity": "error", "event": {"message": "boom"}}],
        "resolvedErrors": [],
        "errorDelta": 1,
    }
    answering(
        monkeypatch,
        {_route(tool): {"success": True, "data": {"errorDiff": error_diff}}},
    )
    result = call(tool, {"element_id": ELEMENT, "position": POINT})
    out = text(result)
    past = CLICK_AND_HOVER_TOOLS[tool][2]
    head = f'{past} element: {ELEMENT}; sent params {{"position": {{"x": 12.5, "y": 40}}}}'
    assert out.startswith(head), out
    assert "Error Diff:" in out
    assert out.index(head) + len(head) <= out.index("Error Diff:")
    assert "boom" in out


@pytest.mark.parametrize("tool", EIGHT)
def test_a_position_does_not_carry_over_to_the_next_call(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    runner = FakeRunner({_route(tool): OK})
    install(monkeypatch, runner)
    call(tool, {"element_id": ELEMENT, "position": POINT})
    install(monkeypatch, runner)
    call(tool, {"element_id": ELEMENT})
    verb = CLICK_AND_HOVER_TOOLS[tool][1]
    assert runner.bodies(_route(tool)) == [
        {"action": verb, "params": {"position": POINT}},
        {"action": verb},
    ]


@pytest.mark.parametrize("tool", EIGHT)
def test_each_tool_declares_exactly_the_arguments_its_verb_reads(tool: str) -> None:
    verb = CLICK_AND_HOVER_TOOLS[tool][1]
    properties = _schema(tool)["properties"]
    assert set(properties) == {"element_id"} | VERB_ARGS[verb]
    assert _schema(tool)["required"] == ["element_id"]


@pytest.mark.parametrize("tool", EIGHT)
def test_position_schema_is_two_required_numbers_in_element_css_px(tool: str) -> None:
    properties = _schema(tool)["properties"]
    assert "position" in properties
    position = dict(properties["position"])
    description = position.pop("description")
    assert position == {
        "type": "object",
        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["x", "y"],
        "additionalProperties": False,
    }
    for phrase in ("CSS px", "border-box top-left", "centre", "params.position"):
        assert phrase in description
    tool_description = next(
        t.description or "" for t in server_mod.TOOLS if t.name == tool
    )
    assert "Pass position to aim at a point inside the element" in tool_description


@pytest.mark.parametrize("tool", ["ui_click", "sdk_click"])
def test_count_and_hold_schemas(tool: str) -> None:
    properties = _schema(tool)["properties"]
    assert {"click_count", "hold_duration"} <= set(properties)
    click_count = dict(properties["click_count"])
    hold_duration = dict(properties["hold_duration"])
    count_description = click_count.pop("description")
    hold_description = hold_duration.pop("description")
    assert click_count == {"type": "integer", "minimum": 1}
    assert hold_duration == {"type": "integer", "minimum": 0}
    assert "dblclick follows the second click" in count_description
    assert "Default 1" in count_description
    assert "params.clickCount" in count_description
    assert "Milliseconds" in hold_description
    assert "Default 0 (no hold)" in hold_description
    assert "params.holdDuration" in hold_description


EXECUTE_WITH_DIFF = {"sdk_execute_with_diff", "ui_execute_with_diff"}
DRAG = {"ui_drag", "sdk_drag"}


def test_no_other_tool_declares_a_pointer_or_drag_point_argument() -> None:
    """``scroll``'s own ``position`` is a scroll target: no tool outside these
    declares the pointer arguments, and only the drag tools declare drag points."""
    allowed_pointer = set(CLICK_AND_HOVER_TOOLS) | EXECUTE_WITH_DIFF
    stray: list[tuple[str, str]] = []
    for tool in server_mod.TOOLS:
        properties = set(tool.inputSchema.get("properties", {}))
        if tool.name not in allowed_pointer:
            stray += [(tool.name, a) for a in POINTER_ARG_NAMES if a in properties]
        if tool.name not in DRAG:
            stray += [
                (tool.name, a)
                for a in ("source_offset", "target_offset", "target_position")
                if a in properties
            ]
    assert stray == []


# =============================================================================
# Phase 2: execute-with-diff
# =============================================================================

DIFF_ROUTES = {
    "sdk_execute_with_diff": "/ui-bridge/sdk/ai/execute-with-diff",
    "ui_execute_with_diff": "/ui-bridge/control/ai/execute-with-diff",
}
DIFF_TOOLS = sorted(DIFF_ROUTES)
DIFF_OK: dict[str, Any] = {
    "success": True,
    "data": {
        "actionSuccess": True,
        "actionResult": {"success": True},
        "diff": {"changes": {"appeared": [], "disappeared": [], "modified": []}},
        "budgetSummary": "",
        "settleTimedOut": False,
        "durationMs": 10,
        "timestamp": 0,
    },
}

# The SDK's built-in element actions (ui-bridge c4d413bb ``action-executor.ts``
# performAction), as a literal: the value actions, then the rest.
BUILTINS = (
    "type",
    "setValue",
    "select",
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
)
POINTER_VALUES: dict[str, Any] = {
    "position": POINT,
    "click_count": 3,
    "hold_duration": 150,
}
REFUSED = [
    (arg, action)
    for arg in POINTER_ARG_NAMES
    for action in BUILTINS
    if arg not in VERB_ARGS.get(action, set())
]


def _diff_call(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]
) -> tuple[Any, FakeRunner]:
    runner = answering(monkeypatch, {DIFF_ROUTES[tool]: DIFF_OK})
    result = call(tool, {"element_id": ELEMENT, **arguments})
    return result, runner


@pytest.mark.parametrize("tool", DIFF_TOOLS)
@pytest.mark.parametrize(
    "action",
    ["click", "hoverClick", "doubleClick", "rightClick", "middleClick", "hover"],
)
def test_execute_with_diff_sends_pointer_args_inside_element_action_params(
    monkeypatch: pytest.MonkeyPatch, tool: str, action: str
) -> None:
    result, runner = _diff_call(
        monkeypatch, tool, {"action": action, "position": {"x": 12.5, "y": 40}}
    )
    assert result.isError is False, text(result)
    (body,) = runner.bodies(DIFF_ROUTES[tool])
    assert body["elementAction"] == {
        "elementId": ELEMENT,
        "action": action,
        "params": {"position": {"x": 12.5, "y": 40}},
    }


@pytest.mark.parametrize("tool", DIFF_TOOLS)
@pytest.mark.parametrize(
    ("action", "arguments", "params"),
    [
        (
            "click",
            {"position": POINT, "click_count": 3, "hold_duration": 150},
            {"position": POINT, "clickCount": 3, "holdDuration": 150},
        ),
        (
            "hoverClick",
            {"position": POINT, "click_count": 2, "hold_duration": 0},
            {"position": POINT, "clickCount": 2, "holdDuration": 0},
        ),
        ("doubleClick", {"hold_duration": 150}, {"holdDuration": 150}),
    ],
)
def test_execute_with_diff_sends_count_and_hold(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    action: str,
    arguments: dict[str, Any],
    params: dict[str, Any],
) -> None:
    result, runner = _diff_call(monkeypatch, tool, {"action": action, **arguments})
    assert result.isError is False, text(result)
    (body,) = runner.bodies(DIFF_ROUTES[tool])
    assert body["elementAction"] == {
        "elementId": ELEMENT,
        "action": action,
        "params": params,
    }


@pytest.mark.parametrize("tool", DIFF_TOOLS)
@pytest.mark.parametrize(("arg", "action"), REFUSED)
def test_execute_with_diff_refuses_a_pointer_arg_on_a_builtin_that_does_not_read_it(
    monkeypatch: pytest.MonkeyPatch, tool: str, arg: str, action: str
) -> None:
    result, runner = _diff_call(
        monkeypatch, tool, {"action": action, arg: POINTER_VALUES[arg]}
    )
    assert result.isError is True
    out = text(result)
    assert f"'{arg}' is not read by the built-in {action!r} action" in out
    assert _all_bodies(runner) == []


@pytest.mark.parametrize("tool", DIFF_TOOLS)
def test_execute_with_diff_merges_value_and_pointer_args_for_a_custom_action(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    result, runner = _diff_call(
        monkeypatch,
        tool,
        {"action": "openRow", "value": "42", "position": POINT, "click_count": 2},
    )
    assert result.isError is False, text(result)
    (body,) = runner.bodies(DIFF_ROUTES[tool])
    assert body["elementAction"] == {
        "elementId": ELEMENT,
        "action": "openRow",
        "params": {"value": "42", "position": POINT, "clickCount": 2},
    }


@pytest.mark.parametrize("tool", DIFF_TOOLS)
def test_execute_with_diff_refuses_a_value_on_unhover(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    result, runner = _diff_call(monkeypatch, tool, {"action": "unhover", "value": "x"})
    assert result.isError is True
    assert "'value' is not read by the built-in 'unhover' action" in text(result)
    assert _all_bodies(runner) == []


@pytest.mark.parametrize("tool", DIFF_TOOLS)
@pytest.mark.parametrize("action", ["click", "hover", "openRow"])
def test_execute_with_diff_without_pointer_args_sends_no_params(
    monkeypatch: pytest.MonkeyPatch, tool: str, action: str
) -> None:
    result, runner = _diff_call(monkeypatch, tool, {"action": action})
    assert result.isError is False, text(result)
    (body,) = runner.bodies(DIFF_ROUTES[tool])
    assert body["elementAction"] == {"elementId": ELEMENT, "action": action}


@pytest.mark.parametrize("tool", DIFF_TOOLS)
def test_execute_with_diff_schema_declares_the_pointer_args(tool: str) -> None:
    properties = _schema(tool)["properties"]
    assert {"position", "click_count", "hold_duration"} <= set(properties)
    position = dict(properties["position"])
    position_description = position.pop("description")
    assert position == {
        "type": "object",
        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["x", "y"],
        "additionalProperties": False,
    }
    assert "scroll target" in position_description
    assert "Passed through to a registered custom action" in position_description
    count = dict(properties["click_count"])
    assert "doubleClick always sends 2" in count.pop("description")
    assert count == {"type": "integer", "minimum": 1}
    hold = dict(properties["hold_duration"])
    assert "Read by click, hoverClick and doubleClick" in hold.pop("description")
    assert hold == {"type": "integer", "minimum": 0}


@pytest.mark.parametrize("tool", DIFF_TOOLS)
@pytest.mark.parametrize(
    "arguments",
    [{"position": {"x": 1}}, {"click_count": 0}, {"hold_duration": -1}],
    ids=["no-y", "count-0", "hold-negative"],
)
def test_execute_with_diff_input_validation_refuses_malformed_pointer_args(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]
) -> None:
    result, runner = _diff_call(monkeypatch, tool, {"action": "click", **arguments})
    assert result.isError is True
    assert "Input validation error" in text(result)
    assert _all_bodies(runner) == []


# =============================================================================
# Phase 2: drag points
# =============================================================================

# tool -> route template
DRAG_TOOLS = {"ui_drag": CONTROL, "sdk_drag": SDK}
SOURCE = "handle"
TARGET = "slot"


def _drag(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]
) -> tuple[Any, FakeRunner, str]:
    route = DRAG_TOOLS[tool].format(SOURCE)
    runner = answering(monkeypatch, {route: OK})
    result = call(tool, {"element_id": SOURCE, **arguments})
    return result, runner, route


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
@pytest.mark.parametrize(
    ("arguments", "params"),
    [
        (
            {"target_element_id": TARGET, "source_offset": {"x": 3, "y": 4}},
            {"target": {"elementId": TARGET}, "sourceOffset": {"x": 3, "y": 4}},
        ),
        (
            {"target_element_id": TARGET, "target_offset": {"x": 5, "y": 6.5}},
            {"target": {"elementId": TARGET}, "targetOffset": {"x": 5, "y": 6.5}},
        ),
        (
            {"target_position": {"x": 300, "y": 120}},
            {"targetPosition": {"x": 300, "y": 120}},
        ),
        (
            {"target_position": {"x": 300, "y": 120}, "source_offset": {"x": 0, "y": 0}},
            {"targetPosition": {"x": 300, "y": 120}, "sourceOffset": {"x": 0, "y": 0}},
        ),
    ],
)
def test_drag_sends_its_points(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, Any],
    params: dict[str, Any],
) -> None:
    result, runner, route = _drag(monkeypatch, tool, arguments)
    assert result.isError is False, text(result)
    assert runner.bodies(route) == [{"action": "drag", "params": params}]


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
def test_drag_to_a_position_says_where(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    result, _runner, _route = _drag(
        monkeypatch, tool, {"target_position": {"x": 300, "y": 120}}
    )
    assert text(result) == f"Dragged {SOURCE} to client point (300, 120)"


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
@pytest.mark.parametrize(
    ("arguments", "phrase"),
    [
        (
            {"target_element_id": TARGET, "target_position": {"x": 1, "y": 2}},
            "both were given",
        ),
        ({}, "neither was given"),
        ({"source_offset": {"x": 1, "y": 2}}, "neither was given"),
    ],
)
def test_drag_needs_exactly_one_target(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, Any],
    phrase: str,
) -> None:
    result, runner, _route = _drag(monkeypatch, tool, arguments)
    assert result.isError is True
    out = text(result)
    assert "exactly one of 'target_element_id' and 'target_position'" in out
    assert phrase in out
    assert _all_bodies(runner) == []


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
def test_drag_refuses_a_target_offset_with_a_target_position(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    result, runner, _route = _drag(
        monkeypatch,
        tool,
        {"target_position": {"x": 1, "y": 2}, "target_offset": {"x": 3, "y": 4}},
    )
    assert result.isError is True
    assert "'target_offset' is relative to the target element" in text(result)
    assert _all_bodies(runner) == []


@pytest.mark.parametrize(
    ("tool", "arguments", "params"),
    [
        (
            "ui_drag",
            {"target_element_id": TARGET, "steps": 5, "hold_delay": 50},
            {"target": {"elementId": TARGET}, "steps": 5, "holdDelay": 50},
        ),
        ("ui_drag", {"target_element_id": TARGET}, {"target": {"elementId": TARGET}}),
        (
            "sdk_drag",
            {"target_element_id": TARGET, "steps": 5},
            {"target": {"elementId": TARGET}, "steps": 5},
        ),
        ("sdk_drag", {"target_element_id": TARGET}, {"target": {"elementId": TARGET}}),
    ],
)
def test_an_unpositioned_drag_sends_todays_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    arguments: dict[str, Any],
    params: dict[str, Any],
) -> None:
    result, runner, route = _drag(monkeypatch, tool, arguments)
    assert result.isError is False, text(result)
    assert runner.bodies(route) == [{"action": "drag", "params": params}]
    assert text(result) == f"Dragged {SOURCE} to {TARGET}"


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
def test_drag_schema_declares_the_points(tool: str) -> None:
    schema = _schema(tool)
    assert schema["required"] == ["element_id"]
    for arg, words in (
        ("source_offset", ("border-box top-left", "centre", "params.sourceOffset")),
        ("target_offset", ("border-box top-left", "centre", "params.targetOffset")),
        ("target_position", ("client", "exactly one", "params.targetPosition")),
    ):
        assert arg in schema["properties"]
        point = dict(schema["properties"][arg])
        description = point.pop("description")
        assert point == {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"],
            "additionalProperties": False,
        }
        for word in words:
            assert word in description, (arg, word)


# A literal, not imported: this file imports nothing from element_action_params
# (see the module docstring), so against master each test runs and is judged on
# its own assertion rather than the whole file failing at collection (the
# no-pointer-argument byte tests pass there by design).
SDK_NOTE = (
    " Honoured from the ui-bridge SDK release with positioned primary clicks "
    "(planned as 0.78.0); an older SDK accepts it without refusing and may not "
    "act on it, so the reply names what was sent, not where it landed."
)
SDK_NOTE_WORDS = ("0.78.0", "older SDK", "not where it landed")
# The verbs whose point ui-bridge 0.77.0 (c4d413bb dispatchRightClick /
# dispatchMiddleClick) already honours: written here, not read from the module.
HONOURED_TODAY = {"rightClick", "middleClick"}


@pytest.mark.parametrize(
    "tool", [*EIGHT, "ui_execute_with_diff", "sdk_execute_with_diff"]
)
def test_every_pointer_argument_says_an_older_sdk_may_not_act_on_it(tool: str) -> None:
    """An older SDK accepts a pointer argument without refusing it, so each one's
    description says so rather than implying it lands."""
    properties = _schema(tool)["properties"]
    declared = [arg for arg in POINTER_ARG_NAMES if arg in properties]
    assert declared
    for arg in declared:
        description = properties[arg]["description"]
        # Today's SDK already honours a right- or middle-click's point: no note.
        verb = CLICK_AND_HOVER_TOOLS[tool][1] if tool in CLICK_AND_HOVER_TOOLS else None
        if verb in HONOURED_TODAY and arg == "position":
            assert SDK_NOTE not in description, tool
            assert "0.78.0" not in description, tool
            continue
        assert SDK_NOTE in description, (tool, arg)
        if verb is None and arg == "position":
            # execute-with-diff can send rightClick / middleClick too: they are
            # named as honoured today BEFORE the release note.
            before, _note, _after = description.partition(SDK_NOTE)
            honoured = " and ".join(sorted(HONOURED_TODAY))
            assert before.endswith(
                "Passed through to a registered custom action. "
                f"{honoured} already honour it on today's SDK; "
                "for the other built-ins:"
            ), tool
        for word in SDK_NOTE_WORDS:
            assert word in description, (tool, arg, word)


@pytest.mark.parametrize("tool", sorted(DRAG_TOOLS))
def test_drag_points_carry_no_sdk_release_note(tool: str) -> None:
    """The drag points are read by today's SDK, so they carry no release note."""
    properties = _schema(tool)["properties"]
    for arg in ("source_offset", "target_offset", "target_position"):
        assert SDK_NOTE not in properties[arg]["description"], arg
        assert "0.78.0" not in properties[arg]["description"], arg
