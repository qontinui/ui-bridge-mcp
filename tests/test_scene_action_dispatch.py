"""The scene action tools, entered through the tool dispatcher.

``server_mod.call_tool`` is the function the SDK's ``tools/call`` handler hands a
tool's name and arguments to. These tests call it themselves, so nothing sits
between the call and the tool but the fake runner it talks to: what each one pins
is what the runner is sent and what the caller reads back.

The direct call skips two things the SDK does around it. It does not check the
arguments against the tool's ``inputSchema`` (tests/test_scene_action_tools.py
drives the tools over a client session, where a mistyped argument is refused
unsent), and it returns a plain content list for an answer, which the SDK wraps in
a result with ``isError`` false. ``_dispatch`` reads both shapes.

A tool's name appears only as the string handed to the dispatcher.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from mcp import types

import ui_bridge_mcp.runtime as runtime
import ui_bridge_mcp.server as server_mod

from .mcp_session import answering


def _dispatch(name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """Call the dispatcher once and read its result: ``(is_error, text)``."""

    async def go() -> tuple[bool, str]:
        try:
            result = await server_mod.call_tool(name, arguments)
        finally:
            if runtime.client is not None:
                await runtime.client.close()
        if isinstance(result, types.CallToolResult):
            items = result.content
            is_error = result.isError
        else:
            items = result
            is_error = False
        return is_error, "\n".join(getattr(item, "text", "") for item in items)

    return asyncio.run(go())


def test_dispatch_sends_a_component_action_and_reports_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "/ui-bridge/sdk/component/scene:main/action/time.freeze"
    runner = answering(
        monkeypatch,
        {
            path: {
                "success": True,
                "data": {
                    "success": True,
                    "durationMs": 12.4,
                    "result": {"frozen": True, "frame": 0, "worldTick": 0},
                    "effectVerification": {
                        "outcome": "Confirmed",
                        "cause": "causal",
                        "containment": {
                            "predictedSubsetObserved": True,
                            "observedSubsetPredicted": True,
                            "activeNegation": False,
                            "coverage": 1,
                        },
                        "durationMs": 9,
                    },
                },
            }
        },
    )

    is_error, report = _dispatch(
        "sdk_component_action",
        {
            "component_id": "scene:main",
            "action_id": "time.freeze",
            "params": {"reason": "capture"},
            "verify_effect": True,
            "timeout_ms": 60000,
        },
    )

    # The component id is one quoted path segment, and the body carries the app's
    # own camelCase names, not the tool's snake_case ones.
    assert runner.targets == [
        "/ui-bridge/sdk/component/scene%3Amain/action/time.freeze"
    ]
    assert runner.requests == [
        (
            "POST",
            path,
            {"params": {"reason": "capture"}, "verifyEffect": True, "timeoutMs": 60000},
        )
    ]
    # The HTTP read timeout is the action's own 60 s plus 10 s of slack, over the
    # 30 s default (the runner itself gives up on a call after 30 s).
    assert runner.read_timeouts == [70.0]
    assert is_error is False
    assert report.splitlines() == [
        "Component action scene:main.time.freeze succeeded in 12ms.",
        "Result:",
        "{",
        '  "frozen": true,',
        '  "frame": 0,',
        '  "worldTick": 0',
        "}",
        "Effect verification: Confirmed (cause: causal; every predicted change "
        "observed: yes; every observed change predicted: yes; coverage: 1)",
    ]


def test_dispatch_sends_a_scene_flow_as_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = "/ui-bridge/sdk/control/batch"
    steps = [
        {
            "type": "componentAction",
            "label": "freeze",
            "componentId": "scene:main",
            "actionId": "time.freeze",
            "verifyEffect": True,
            "requestId": "flow-1",
        },
        {
            "type": "componentAction",
            "label": "camera",
            "componentId": "scene:main",
            "actionId": "camera.set",
            "params": {"position": [0, 2, 5], "target": [0, 0, 0]},
            "timeoutMs": 60000,
            # A key this server does not know, as a newer app's step may carry.
            "futureKey": {"nested": [1, None]},
        },
        {
            "type": "componentAction",
            "label": "step",
            "componentId": "scene:main",
            "actionId": "time.step",
            "params": {"n": 1},
        },
        {"type": "snapshot", "label": "after"},
    ]
    verified = {
        "outcome": "Confirmed",
        "cause": "causal",
        "containment": {
            "predictedSubsetObserved": True,
            "observedSubsetPredicted": True,
            "activeNegation": False,
            "coverage": 1,
        },
        "durationMs": 9,
    }
    frozen = {
        "success": True,
        "durationMs": 12.4,
        "result": {"frozen": True, "frame": 0},
        "effectVerification": verified,
        "requestId": "flow-1",
    }
    camera = {
        "success": True,
        "durationMs": 4.1,
        "result": {"camera": {"position": [0, 2, 5], "target": [0, 0, 0], "fov": 50}},
    }
    stepped = {"success": True, "durationMs": 6.0, "result": {"frame": 1}}
    runner = answering(
        monkeypatch,
        {
            batch: {
                "success": True,
                "data": {
                    "success": True,
                    "results": [
                        {
                            "index": 0,
                            "type": "componentAction",
                            "label": "freeze",
                            "success": True,
                            "durationMs": 3.2,
                            "data": frozen,
                        },
                        {
                            "index": 1,
                            "type": "componentAction",
                            "label": "camera",
                            "success": True,
                            "durationMs": 3.2,
                            "data": camera,
                        },
                        {
                            "index": 2,
                            "type": "componentAction",
                            "label": "step",
                            "success": True,
                            "durationMs": 3.2,
                            "data": stepped,
                        },
                        {
                            "index": 3,
                            "type": "snapshot",
                            "label": "after",
                            "success": True,
                            "durationMs": 3.2,
                            "data": {"scenes": []},
                        },
                    ],
                    "completed": 4,
                    "total": 4,
                    "succeededCount": 4,
                    "failedCount": 0,
                    "skippedCount": 0,
                    "durationMs": 41.0,
                },
            }
        },
    )

    is_error, report = _dispatch("sdk_control_batch", {"steps": steps})

    # ONE request, the steps under the canonical key exactly as given: same
    # order, same keys in the same order, and the key this server does not know.
    assert runner.requests == [("POST", batch, {"actions": steps})]
    assert json.dumps(runner.bodies(batch)[0]["actions"]) == json.dumps(steps)
    # The HTTP read timeout is the 60 s the camera step may run plus 10 s of
    # slack, over the 30 s default (the runner itself gives up on a call after
    # 30 s).
    assert runner.read_timeouts == [70.0]
    assert is_error is False
    assert report.splitlines() == [
        "Batch succeeded: 4 of 4 steps ran (4 succeeded, 0 failed, 0 not run) in 41ms.",
        '  [0] componentAction "freeze" OK (3ms)',
        '      {"frozen":true,"frame":0}',
        "      Effect verification: Confirmed (cause: causal; every predicted "
        "change observed: yes; every observed change predicted: yes; coverage: 1)",
        '  [1] componentAction "camera" OK (3ms)',
        '      {"camera":{"position":[0,2,5],"target":[0,0,0],"fov":50}}',
        '  [2] componentAction "step" OK (3ms)',
        '      {"frame":1}',
        '  [3] snapshot "after" OK (3ms)',
        '      {"scenes":[]}',
    ]

    # The same flow with camera.set refused: the batch stops there under the
    # default stop_on_error, and the report names the refused step by its code
    # and says how many steps never ran.
    summary = "controlBatch step 1 failed: camera.set needs a target"
    refused = answering(
        monkeypatch,
        {
            batch: {
                "success": False,
                "error": summary,
                "code": "invalid_params",
                "data": {
                    "success": False,
                    "error": summary,
                    "code": "invalid_params",
                    "results": [
                        {
                            "index": 0,
                            "type": "componentAction",
                            "label": "freeze",
                            "success": True,
                            "durationMs": 3.2,
                            "data": frozen,
                        },
                        {
                            "index": 1,
                            "type": "componentAction",
                            "label": "camera",
                            "success": False,
                            "durationMs": 3.2,
                            "error": "camera.set needs a target",
                            "code": "invalid_params",
                            "data": {
                                "success": False,
                                "error": "camera.set needs a target",
                                "code": "invalid_params",
                                "failureDetails": {
                                    "errorCode": "UB-ACTION-FAILED",
                                    "message": "camera.set needs a target",
                                },
                                "durationMs": 1.2,
                            },
                        },
                    ],
                    "completed": 2,
                    "total": 4,
                    "succeededCount": 1,
                    "failedCount": 1,
                    "skippedCount": 2,
                    "durationMs": 41.0,
                },
            }
        },
    )

    is_error, report = _dispatch("sdk_control_batch", {"steps": steps})

    assert refused.requests == [("POST", batch, {"actions": steps})]
    assert refused.read_timeouts == [70.0]
    assert is_error is True
    assert report.splitlines() == [
        f"Error: [code=invalid_params status=200] {summary}",
        "Batch FAILED: 2 of 4 steps ran (1 succeeded, 1 failed, 2 not run) in 41ms.",
        '  [0] componentAction "freeze" OK (3ms)',
        '      {"frozen":true,"frame":0}',
        "      Effect verification: Confirmed (cause: causal; every predicted "
        "change observed: yes; every observed change predicted: yes; coverage: 1)",
        '  [1] componentAction "camera" FAILED: [code=invalid_params] '
        "camera.set needs a target (3ms)",
        '      {"failureDetails":{"errorCode":"UB-ACTION-FAILED","message":'
        '"camera.set needs a target"}}',
        "  2 step(s) not run: an earlier step failed and stop_on_error stopped "
        "the batch.",
    ]


def test_dispatch_lifts_a_refused_element_action_to_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "/ui-bridge/sdk/element/scene:main:cube-1/action"
    runner = answering(
        monkeypatch,
        {
            # A WebSocket-transport app answers the action's own body, with no
            # ``data`` key; its verdict is the body's own ``success``.
            path: {
                "success": False,
                "error": "the cube is pinned",
                "code": "entity_frozen",
                "failureDetails": {
                    "errorCode": "UB-ACTION-FAILED",
                    "message": "the cube is pinned",
                },
                "durationMs": 1.2,
                "timestamp": 1_765_000_000_000,
            }
        },
    )

    is_error, report = _dispatch(
        "sdk_element_action",
        {"element_id": "scene:main:cube-1", "action": "spin", "params": {"speed": 2}},
    )

    assert runner.requests == [
        ("POST", path, {"action": "spin", "params": {"speed": 2}})
    ]
    assert is_error is True
    assert report == "Error: [code=entity_frozen status=200] the cube is pinned"


def test_dispatch_reports_a_code_that_only_failure_details_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "/ui-bridge/sdk/component/scene:main/action/spin"
    runner = answering(
        monkeypatch,
        {
            # An executor's refusal has no top-level ``code``: its canonical one
            # is ``failureDetails.errorCode``, and it rides inside a success
            # envelope as an HTTP-transport app answers it.
            path: {
                "success": True,
                "data": {
                    "success": False,
                    "error": "Action not found: spin",
                    "failureDetails": {"errorCode": "UB-UNSUPPORTED-ACTION"},
                    "durationMs": 0.5,
                    "timestamp": 1_765_000_000_000,
                },
            }
        },
    )

    is_error, report = _dispatch(
        "sdk_component_action", {"component_id": "scene:main", "action_id": "spin"}
    )

    # No params still sends a JSON object: the runner refuses a request with no
    # body at all.
    assert runner.requests == [("POST", path, {})]
    assert is_error is True
    assert report == (
        "Error: [code=UB-UNSUPPORTED-ACTION status=200] Action not found: spin"
    )


def test_dispatch_runs_an_element_action_over_a_bare_websocket_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare success keeps its result, and the element id is one path segment.

    Without ``bare_outcome`` a body with no ``data`` key comes back as a success
    with no data, and the result block is lost; without the quote the ``/`` in
    the id splits the route.
    """
    element = "scene:main:rig/arm"
    path = f"/ui-bridge/sdk/element/{element}/action"
    runner = answering(
        monkeypatch,
        {
            path: {
                "success": True,
                "durationMs": 2.5,
                "result": {"spun": 2},
                "timestamp": 1_765_000_000_000,
            }
        },
    )

    is_error, report = _dispatch(
        "sdk_element_action", {"element_id": element, "action": "spin"}
    )

    assert runner.targets == ["/ui-bridge/sdk/element/scene%3Amain%3Arig%2Farm/action"]
    assert runner.requests == [("POST", path, {"action": "spin"})]
    assert is_error is False
    assert report.splitlines() == [
        f"Executed action 'spin' on element: {element}",
        "Result:",
        "{",
        '  "spun": 2',
        "}",
    ]
