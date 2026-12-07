"""Absent is not clean, and failures carry a typed code.

Plan 2026-09-20-ui-bridge-observations-distinguish-cannot-see-from-not-present-
and-carry-provenance, Phase 3 (ui-bridge-mcp):

- ``generate_visual_description`` prints ``<label>: UNKNOWN (field absent from
  snapshot)`` for an absent field instead of the clean statement its default
  used to produce, and keeps the clean rendering for a present-but-empty field.
  Each changed site gets a pair: absent -> UNKNOWN, present -> no UNKNOWN for
  that label, and the two outputs differ.
- ``UIBridgeClient._request`` carries a machine-readable ``code`` and the HTTP
  ``status`` on every failure, and the tool-result text carries the code.
"""

from __future__ import annotations

import asyncio
import copy
import json
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from mcp import types

import ui_bridge_mcp.agent_view as agent_view
import ui_bridge_mcp.runtime as runtime
import ui_bridge_mcp.server as server_mod
from ui_bridge_mcp.client import (
    CODE_APP_UNREACHABLE,
    CODE_PRODUCER_FAILED,
    UIBridgeClient,
    UIBridgeResponse,
    extract_code,
    render_body_error,
)
from ui_bridge_mcp.screenshot import ABSENT_FIELD, generate_visual_description

# =============================================================================
# Fixtures / helpers
# =============================================================================


def _element(eid: str, *, with_state: bool = True) -> dict[str, Any]:
    el: dict[str, Any] = {"id": eid, "type": "button", "category": "interactive"}
    if with_state:
        el["state"] = {
            "visible": True,
            "rect": {"x": 100, "y": 300, "width": 80, "height": 30},
        }
    return el


def _full_snapshot() -> dict[str, Any]:
    """A snapshot where every field the description reads is present and clean."""
    return {
        "elements": [_element("a"), _element("b")],
        "viewport": {
            "viewportWidth": 1280,
            "viewportHeight": 720,
            "scrollY": 0,
            "canScrollDown": False,
        },
        "page": {"title": "Home", "pathname": "/"},
        "modalStack": {"activeModals": []},
        "toasts": {"activeToasts": []},
        "errorSummary": {"health": "healthy", "errorCount": 0, "warningCount": 0},
    }


def _describe(snapshot: dict[str, Any]) -> str:
    raw = snapshot.get("elements")
    elements = raw if isinstance(raw, list) else None
    return generate_visual_description(elements, snapshot)


def _unknown(label: str) -> str:
    return f"{label}: {ABSENT_FIELD}"


# =============================================================================
# (a) generate_visual_description — one absent/present pair per changed site
# =============================================================================


def test_full_snapshot_has_no_unknown() -> None:
    desc = _describe(_full_snapshot())
    assert "UNKNOWN" not in desc
    assert "Viewport: 1280x720px" in desc
    assert "Elements: 2 visible" in desc


def test_absent_visible_is_not_counted_visible() -> None:
    # domain_spec/ui-bridge b2-d-mcp-absent-visible-counts-as-visible: an element
    # with a rect and no ``visible`` field used to land in "N visible".
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    del absent["elements"][1]["state"]["visible"]
    assert "Elements: 2 visible" in _describe(present)
    out = _describe(absent)
    assert "Elements: 1 visible" in out
    assert _unknown("Visibility of 1 element") in out
    # The breakdown counts the same population as "N visible" ...
    assert "Interactive: 1, Content: 0" in out
    assert "  button: 1" in out
    # ... while layout still sees both, since it needs geometry only.
    assert "  left-sidebar: 2 elements" in out


def test_null_visible_is_unknown_not_hidden() -> None:
    snap = _full_snapshot()
    snap["elements"][0]["state"]["visible"] = None
    snap["elements"][1]["state"]["visible"] = None
    out = _describe(snap)
    assert "Elements: 0 visible" in out
    assert _unknown("Visibility of 2 elements") in out


def test_explicitly_hidden_element_is_neither_visible_nor_unknown() -> None:
    snap = _full_snapshot()
    snap["elements"][1]["state"]["visible"] = False
    out = _describe(snap)
    assert "Elements: 1 visible" in out
    assert "Visibility of" not in out


def test_error_summary_absent_vs_healthy() -> None:
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    del absent["errorSummary"]

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert "UNKNOWN" in out_absent
    assert _unknown("Health") in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_error_summary_present_without_health_key_is_unknown() -> None:
    snap = _full_snapshot()
    del snap["errorSummary"]["health"]
    assert _unknown("Health") in _describe(snap)


def test_error_summary_unhealthy_still_renders() -> None:
    snap = _full_snapshot()
    snap["errorSummary"] = {"health": "degraded", "errorCount": 2, "warningCount": 0}
    desc = _describe(snap)
    assert "Health: degraded" in desc
    assert "Errors: 2" in desc
    assert "UNKNOWN" not in desc


def test_unhealthy_counts_absent_vs_present() -> None:
    present = _full_snapshot()
    present["errorSummary"] = {"health": "degraded", "errorCount": 0, "warningCount": 0}
    absent = _full_snapshot()
    absent["errorSummary"] = {"health": "degraded"}

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert _unknown("  Errors") in out_absent
    assert _unknown("  Warnings") in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_scroll_fields_absent_vs_present() -> None:
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    del absent["viewport"]["scrollY"]
    del absent["viewport"]["canScrollDown"]

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert _unknown("Scroll") in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_scroll_without_document_height_invents_no_percentage() -> None:
    snap = _full_snapshot()
    snap["viewport"] = {"viewportWidth": 800, "viewportHeight": 600, "scrollY": 500}
    desc = _describe(snap)
    assert "Scroll: 500px down" in desc
    assert "%" not in desc
    assert _unknown("  Document height") in desc
    assert _unknown("  More content below") in desc


def test_scroll_with_document_height_keeps_percentage() -> None:
    snap = _full_snapshot()
    snap["viewport"] = {
        "viewportWidth": 800,
        "viewportHeight": 600,
        "scrollY": 500,
        "documentHeight": 1600,
        "canScrollDown": True,
    }
    desc = _describe(snap)
    assert "Scroll: 50% down (500px)" in desc
    assert "More content below" in desc
    assert "UNKNOWN" not in desc


def test_scroll_position_absent_with_can_scroll_present() -> None:
    snap = _full_snapshot()
    snap["viewport"] = {
        "viewportWidth": 800,
        "viewportHeight": 600,
        "canScrollDown": True,
    }
    desc = _describe(snap)
    assert _unknown("Scroll position") in desc
    assert "  More content below" in desc


def test_state_null_is_unmeasured_not_a_crash() -> None:
    snap = _full_snapshot()
    snap["elements"] = [{"id": "a", "state": None}]
    desc = _describe(snap)
    assert "Elements: 0 visible" in desc
    assert _unknown("Geometry of 1 element") in desc
    assert "Visibility of" not in desc  # never reported twice


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("modalStack", "Modals"),
        ("toasts", "Toasts"),
    ],
)
def test_collection_container_absent_vs_present_empty(field: str, label: str) -> None:
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    del absent[field]

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert _unknown(label) in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


@pytest.mark.parametrize(
    ("field", "key", "label"),
    [
        ("modalStack", "activeModals", "Modals"),
        ("toasts", "activeToasts", "Toasts"),
    ],
)
def test_collection_key_absent_inside_present_container(
    field: str, key: str, label: str
) -> None:
    snap = _full_snapshot()
    del snap[field][key]
    assert _unknown(label) in _describe(snap)


def test_present_modal_and_toasts_render_as_before() -> None:
    snap = _full_snapshot()
    snap["modalStack"] = {"activeModals": [{"id": "dlg", "title": "Confirm"}]}
    snap["toasts"] = {"activeToasts": [{"severity": "error", "text": "Boom"}]}
    desc = _describe(snap)
    assert "Modal open: Confirm" in desc
    assert "Active toasts: 1" in desc
    assert "[error] Boom" in desc
    assert "UNKNOWN" not in desc


def test_viewport_absent_vs_present() -> None:
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    del absent["viewport"]

    out_absent = _describe(absent)
    out_present = _describe(present)

    # The fabricated 1920x1080 default is gone; so are layout and scroll
    # statements derived from it.
    assert _unknown("Viewport") in out_absent
    assert _unknown("Layout") in out_absent
    assert _unknown("Scroll") in out_absent
    assert "1920x1080" not in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_viewport_without_dimensions_is_unknown() -> None:
    snap = _full_snapshot()
    snap["viewport"] = {"scrollY": 0}
    desc = _describe(snap)
    assert _unknown("Viewport") in desc
    assert "1920x1080" not in desc


def test_elements_absent_vs_present_empty() -> None:
    present = _full_snapshot()
    present["elements"] = []
    absent = copy.deepcopy(present)
    del absent["elements"]

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert _unknown("Elements") in out_absent
    assert _unknown("Layout") in out_absent
    assert "0 visible" not in out_absent
    assert "Interactive: 0" not in out_absent
    assert "Elements: 0 visible" in out_present
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_elements_without_state_are_counted_not_dropped() -> None:
    present = _full_snapshot()
    absent = copy.deepcopy(present)
    absent["elements"] = [_element("a"), _element("b", with_state=False)]

    out_absent = _describe(absent)
    out_present = _describe(present)

    assert _unknown("Geometry of 1 element") in out_absent
    assert "UNKNOWN" not in out_present
    assert out_absent != out_present


def test_rect_key_absent_counts_but_rect_null_does_not() -> None:
    snap = _full_snapshot()
    snap["elements"] = [
        {"id": "a", "state": {"visible": True}},  # rect key absent -> unmeasured
        {"id": "b", "state": {"visible": True, "rect": None}},  # stated: no rect
        {"id": "c", "state": {"visible": False}},  # stated invisible
    ]
    desc = _describe(snap)
    assert _unknown("Geometry of 1 element") in desc
    assert "Visibility of" not in desc  # never reported twice


def test_page_null_does_not_crash() -> None:
    snap = _full_snapshot()
    snap["page"] = None
    assert "Page:" not in _describe(snap)


# =============================================================================
# (b) _request carries a typed code and the HTTP status
# =============================================================================


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
    return port


def _client(monkeypatch: pytest.MonkeyPatch, port: int = 1) -> UIBridgeClient:
    monkeypatch.delenv("QONTINUI_RUNNER_PORT", raising=False)
    monkeypatch.delenv("QONTINUI_RUNNER_HOST", raising=False)
    return UIBridgeClient(host="127.0.0.1", port=port)


def _mocked(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> UIBridgeClient:
    c = _client(monkeypatch)
    c._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return c


def _run(c: UIBridgeClient, method: str = "GET") -> UIBridgeResponse:
    async def go() -> UIBridgeResponse:
        try:
            return await c._request(method, "/ui-bridge/sdk/snapshot")
        finally:
            await c.close()

    return asyncio.run(go())


def test_unreachable_port_is_app_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _run(_client(monkeypatch, _closed_port()))
    assert resp.success is False
    assert resp.code == CODE_APP_UNREACHABLE == "app_unreachable"
    assert resp.status is None


def test_read_timeout_is_producer_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is False
    assert resp.code == CODE_PRODUCER_FAILED == "producer_failed"
    assert resp.error is not None and "timeout" in resp.error
    assert resp.status is None


def test_connect_timeout_is_app_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("no route", request=request)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == CODE_APP_UNREACHABLE
    assert resp.error is not None and "timeout" in resp.error


def test_http_500_keeps_body_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"success": False, "error": "x", "code": "UB-NET-ERROR"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is False
    assert resp.code == "UB-NET-ERROR"
    assert resp.status == 500
    assert resp.error is not None and "x" in resp.error


def test_http_500_runner_error_detail_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {
        "success": False,
        "error": "runner said no",
        "error_detail": {"code": "RUNNER_REQUIRED", "message": "runner said no"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "RUNNER_REQUIRED"
    assert resp.status == 503


def test_http_500_observation_envelope_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {
        "status": "unknown",
        "unknown": {"code": "input_missing", "detail": "no elements key"},
        "provenance": {},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "input_missing"
    assert resp.status == 500


def test_http_500_unparseable_body_is_producer_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>bad gateway</html>")

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == CODE_PRODUCER_FAILED
    assert resp.status == 502
    assert resp.error is not None and "bad gateway" in resp.error


def test_200_without_success_key_is_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"x": 1}})

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is False
    assert resp.status == 200


def test_200_non_object_body_is_producer_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2])

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is False
    assert resp.code == CODE_PRODUCER_FAILED


def test_200_wrapped_unknown_envelope_surfaces_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "success": True,
        "data": {
            "status": "unknown",
            "unknown": {"code": "producer_not_run", "detail": "no components"},
            "provenance": {},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is True
    assert resp.code == "producer_not_run"
    assert resp.status == 200


def test_extract_code_precedence_and_absence() -> None:
    assert extract_code(None) is None
    assert extract_code({"success": True, "data": {"status": "measured"}}) is None
    assert extract_code({"code": "A", "error_code": "B"}) == "A"
    assert extract_code({"error_code": "B"}) == "B"
    assert (
        extract_code(
            {
                "error_detail": {"code": "C"},
                "data": {"status": "unknown", "unknown": {"code": "D"}},
            }
        )
        == "C"
    )


def test_describe_error_prefixes_code_and_status() -> None:
    r = UIBridgeResponse(success=False, error="boom", code="UB-NET-ERROR", status=500)
    assert r.describe_error() == "[code=UB-NET-ERROR status=500] boom"
    assert UIBridgeResponse(success=False, error="plain").describe_error() == "plain"


# =============================================================================
# (c) the tool result carries the typed code
# =============================================================================


def _call_tool(name: str, arguments: dict[str, Any]) -> str:
    async def go() -> str:
        try:
            result = await server_mod.call_tool(name, arguments)
        finally:
            if runtime.client is not None:
                await runtime.client.close()
        # A failure comes back as a CallToolResult carrying isError; read its
        # content. tests/test_tool_error_flag.py pins the flag itself.
        items = result.content if isinstance(result, types.CallToolResult) else result
        return "\n".join(getattr(item, "text", "") for item in items)

    return asyncio.run(go())


def test_tool_result_carries_app_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "client", _client(monkeypatch, _closed_port()))
    text = _call_tool("ui_health", {})
    assert "code=app_unreachable" in text


def test_tool_result_carries_body_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, json={"success": False, "error": "x", "code": "UB-NET-ERROR"}
        )

    monkeypatch.setattr(runtime, "client", _mocked(monkeypatch, handler))
    text = _call_tool("sdk_visual_description", {})
    assert "code=UB-NET-ERROR" in text
    assert "status=500" in text


def test_visual_description_tool_renders_absent_fields_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot with no errorSummary/elements never renders as healthy/empty."""

    def handler(request: httpx.Request) -> httpx.Response:
        snap = {"viewport": {"viewportWidth": 800, "viewportHeight": 600}}
        return httpx.Response(200, content=json.dumps({"success": True, "data": snap}))

    monkeypatch.setattr(runtime, "client", _mocked(monkeypatch, handler))
    text = _call_tool("sdk_visual_description", {})
    assert _unknown("Health") in text
    assert _unknown("Elements") in text
    assert "0 visible" not in text


def test_tool_error_result_carries_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool that fails through ``_error_result`` (ui_snapshot) shows the code."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, json={"success": False, "error": "x", "code": "UB-NET-ERROR"}
        )

    monkeypatch.setattr(runtime, "client", _mocked(monkeypatch, handler))
    text = _call_tool("ui_snapshot", {})
    assert text.startswith("Error: [code=UB-NET-ERROR status=500]")


def test_http_422_runner_body_keeps_recovery_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "success": False,
        "error": "Element 'btn-sav' not found",
        "code": "ELEMENT_NOT_FOUND",
        "hint": {"closestMatch": "btn-save", "distance": 1},
        "suggestions": ["Re-take a snapshot", "Use btn-save"],
        "error_detail": {
            "code": "ELEMENT_NOT_FOUND",
            "message": "Element 'btn-sav' not found",
            "recovery": "RESNAPSHOT",
            "context": {"element_id": "btn-sav"},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "ELEMENT_NOT_FOUND"
    assert resp.status == 422
    assert resp.error is not None
    lines = resp.error.splitlines()
    assert lines[0] == "API error 422: Element 'btn-sav' not found"
    assert 'hint: {"closestMatch":"btn-save","distance":1}' in lines
    assert "suggestions: Re-take a snapshot; Use btn-save" in lines
    assert "recovery: RESNAPSHOT" in lines
    assert 'context: {"element_id":"btn-sav"}' in lines


def test_http_422_refusal_body_keeps_refusal_and_next_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post-qontinui-runner#3131 envelope: a typed ``refusal``, a
    NextAction-shaped ``recovery``, and no ``suggestions``."""
    body = {
        "success": False,
        "error": "Element 'btn-sav' not found",
        "code": "ELEMENT_NOT_FOUND",
        "hint": {"closestMatch": "btn-save", "distance": 1},
        "refusal": {
            "code": "element_not_found",
            "discriminator": "btn-sav",
            "next_action": {"kind": "resnapshot"},
            "glossary_terms": ["snapshot"],
            "detail": "no element with id btn-sav in the registry",
            "observed_at": "2026-11-22T00:00:00Z",
            "source": "runner",
        },
        "error_detail": {
            "code": "ELEMENT_NOT_FOUND",
            "message": "Element 'btn-sav' not found",
            "recovery": {"kind": "resnapshot"},
            "context": {"element_id": "btn-sav"},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "ELEMENT_NOT_FOUND"
    assert resp.error is not None
    lines = resp.error.splitlines()
    assert lines[0] == "API error 422: Element 'btn-sav' not found"
    assert "refusal: element_not_found (btn-sav)" in lines
    assert "next: resnapshot" in lines
    assert "refusal detail: no element with id btn-sav in the registry" in lines
    assert "glossary: snapshot" in lines
    # The same NextAction in error_detail.recovery is not repeated.
    assert not any(line.startswith("recovery:") for line in lines)
    assert not any(line.startswith("suggestions:") for line in lines)
    assert 'context: {"element_id":"btn-sav"}' in lines


def test_recovery_differing_from_next_action_is_kept() -> None:
    body = {
        "error": "x",
        "refusal": {"code": "c", "next_action": {"kind": "resnapshot"}},
        "error_detail": {"recovery": "RESNAPSHOT"},
    }
    assert render_body_error(body, "").splitlines() == [
        "x",
        "refusal: c",
        "next: resnapshot",
        "recovery: RESNAPSHOT",
    ]


def test_error_detail_code_wins_over_refusal_code() -> None:
    body = {
        "error": "x",
        "error_detail": {"code": "ELEMENT_NOT_FOUND"},
        "refusal": {"code": "element_not_found", "next_action": {"kind": "resnapshot"}},
    }
    assert extract_code(body) == "ELEMENT_NOT_FOUND"


@pytest.mark.parametrize(
    ("refusal", "rendered"),
    [
        ({}, []),
        ("denied", ["refusal: denied"]),
        ({"detail": "d"}, ['refusal: {"detail":"d"}']),
        ({"code": "c", "detail": ""}, ["refusal: c"]),
        (
            {
                "code": "unknown",
                "next_action": {"kind": "none_terminal"},
                "unrecognised_code": "quota_exceeded",
                "unrecognised_glossary_terms": [],
                "observed_at": "2026-11-22T00:00:00Z",
                "source": "runner",
            },
            [
                "refusal: unknown",
                "next: none_terminal",
                'refusal extra: {"unrecognised_code":"quota_exceeded"}',
            ],
        ),
        (
            {
                "code": "c",
                "next_action": {"kind": "none_terminal"},
                "glossary_terms": [None, "", "term"],
            },
            ["refusal: c", "next: none_terminal", "glossary: term"],
        ),
        # Follow-up f918b7b7: an empty list says nothing, an empty kind adds
        # no blank "next:" line, and a wrongly typed detail or glossary_terms
        # is echoed rather than dropped.
        ([], []),
        ({"code": "c", "next_action": {"kind": ""}}, ["refusal: c"]),
        ({"code": "c", "next_action": []}, ["refusal: c"]),
        (
            {"code": "c", "next_action": {"kind": "", "target": "t"}},
            ["refusal: c", "next: target=t"],
        ),
        (
            {"code": "c", "detail": {"why": 1}, "glossary_terms": "snapshot"},
            ["refusal: c", 'refusal detail: {"why":1}', "glossary: snapshot"],
        ),
        (
            {"code": "c", "glossary_terms": ["term", 7, {"t": 1}]},
            ["refusal: c", 'glossary: term, 7, {"t":1}'],
        ),
    ],
)
def test_degenerate_refusals_render_no_noise(refusal: Any, rendered: list[str]) -> None:
    body = {"error": "x", "refusal": refusal, "error_detail": {"recovery": ""}}
    assert render_body_error(body, "").splitlines() == ["x", *rendered]


def test_a_tool_failure_carries_the_refusal_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end: a runner refusal reaches the tool's text through call_tool."""
    body = {
        "success": False,
        "error": "Element 'btn-sav' not found",
        "refusal": {
            "code": "element_not_found",
            "discriminator": "btn-sav",
            "next_action": {"kind": "resnapshot"},
            "glossary_terms": ["snapshot"],
            "detail": "no element with id btn-sav",
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=body)

    monkeypatch.setattr(runtime, "client", _mocked(monkeypatch, handler))
    lines = _call_tool("ui_snapshot", {}).splitlines()
    assert "refusal: element_not_found (btn-sav)" in lines
    assert "next: resnapshot" in lines
    assert "refusal detail: no element with id btn-sav" in lines
    assert "glossary: snapshot" in lines


def test_refusal_code_is_the_code_when_no_other_field_carries_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "error": "x",
        "refusal": {
            "code": "upstream_timeout",
            "next_action": {"kind": "retry_later", "retry_after_s": 2},
            "glossary_terms": [],
            "observed_at": "2026-11-22T00:00:00Z",
            "source": "runner",
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"success": False, **body})

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "upstream_timeout"
    assert resp.error is not None
    assert resp.error.splitlines() == [
        "API error 503: x",
        "refusal: upstream_timeout",
        "next: retry_later retry_after_s=2",
    ]


@pytest.mark.parametrize(
    ("recovery", "rendered"),
    [
        # Legacy RecoveryHint serde spellings, rendered verbatim.
        ("RESNAPSHOT", "RESNAPSHOT"),
        ({"RETRY_AFTER_MS": 1000}, "RETRY_AFTER_MS 1000"),
        # NextAction (qontinui-runner#3131 and later).
        ({"kind": "resnapshot"}, "resnapshot"),
        ({"kind": "retry_later", "retry_after_s": 1}, "retry_later retry_after_s=1"),
        # A retry_later target is what to re-check first, never what to retry.
        (
            {"kind": "retry_later", "target": "the saved file", "retry_after_s": 3},
            "retry_later retry_after_s=3 check_first=the saved file",
        ),
        # Fields this client does not name are kept, not dropped.
        (
            {"kind": "unrecognised", "unrecognised_kind": "reboot"},
            "unrecognised unrecognised_kind=reboot",
        ),
        (
            {"kind": "set_setting", "target": "paths.plans_dir"},
            "set_setting target=paths.plans_dir",
        ),
    ],
)
def test_recovery_renders_both_wire_shapes(recovery: Any, rendered: str) -> None:
    body = {"error": "x", "error_detail": {"recovery": recovery}}
    lines = render_body_error(body, "").splitlines()
    assert lines == ["x", f"recovery: {rendered}"]


def test_http_error_unparseable_body_is_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="E" * 5000)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.error is not None
    assert len(resp.error) < 700
    assert "(5000 chars)" in resp.error


def test_200_success_false_without_code_is_producer_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"success": False, "error": "nope", "suggestions": ["retry"]}
        )

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.success is False
    assert resp.code == CODE_PRODUCER_FAILED
    assert resp.error == "nope\nsuggestions: retry"


def test_unsupported_method_carries_code(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _run(_client(monkeypatch), method="PATCH")
    assert resp.success is False
    assert resp.code == CODE_PRODUCER_FAILED


# =============================================================================
# Round 2: null is not clean, and state:null never crashes a snapshot tool
# =============================================================================


def test_can_scroll_down_null_is_unknown() -> None:
    present = _full_snapshot()
    null = copy.deepcopy(present)
    null["viewport"]["canScrollDown"] = None
    null["viewport"]["scrollY"] = None

    out_null = _describe(null)
    assert _unknown("Scroll") in out_null
    assert "UNKNOWN" not in _describe(present)

    only_down_null = copy.deepcopy(present)
    only_down_null["viewport"]["canScrollDown"] = None
    assert _unknown("  More content below") in _describe(only_down_null)


def test_unhealthy_counts_null_are_unknown() -> None:
    snap = _full_snapshot()
    snap["errorSummary"] = {
        "health": "degraded",
        "errorCount": None,
        "warningCount": None,
    }
    desc = _describe(snap)
    assert _unknown("  Errors") in desc
    assert _unknown("  Warnings") in desc


def test_wrapped_envelope_detail_is_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        "success": False,
        "data": {
            "status": "unknown",
            "unknown": {"code": "stale_input", "detail": "frame older than 5s"},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    resp = _run(_mocked(monkeypatch, handler))
    assert resp.code == "stale_input"
    assert resp.error == "frame older than 5s"


_NULL_STATE_SNAPSHOT = {
    "elements": [
        {"id": "a", "type": "button", "label": "A", "state": None},
        {
            "id": "b",
            "type": "input",
            "label": "B",
            "state": {"visible": True, "value": "x" * 50},
        },
    ],
    "components": [{"id": "c", "state": None}],
}


def _snapshot_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json={"success": True, "data": copy.deepcopy(_NULL_STATE_SNAPSHOT)}
    )


@pytest.mark.parametrize("tool", ["ui_snapshot", "sdk_snapshot"])
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"agent_mode": True},
        {"max_content_length": 10},
        {"agent_mode": True, "max_content_length": 10},
    ],
)
def test_snapshot_tools_survive_state_null(
    monkeypatch: pytest.MonkeyPatch, tool: str, arguments: dict[str, Any]
) -> None:
    monkeypatch.setattr(runtime, "client", _mocked(monkeypatch, _snapshot_handler))
    text = _call_tool(tool, arguments)
    assert "NoneType" not in text
    assert not text.startswith("Error:")


def test_null_health_and_null_toast_text_render_unknown_not_none_or_crash() -> None:
    from ui_bridge_mcp.screenshot import generate_visual_description

    snap = {
        "viewport": {
            "viewportWidth": 800,
            "viewportHeight": 600,
            "scrollY": 0,
            "canScrollDown": False,
            "documentHeight": 600,
        },
        "errorSummary": {"health": None, "errorCount": 0, "warningCount": 0},
        "toasts": {"activeToasts": [{"severity": None, "text": None}, None]},
        "modalStack": {"activeModals": []},
    }
    out = generate_visual_description([], snap)
    assert "Health: None" not in out
    assert "Health: UNKNOWN" in out
    assert "UNKNOWN (no text)" in out
    assert "[info]" in out


# =============================================================================
# Absent ``visible`` outside the visual description
# =============================================================================


_NOT_GIVEN: Any = object()


def _bare(visible: Any = _NOT_GIVEN, **state: Any) -> dict[str, Any]:
    """An element whose state omits ``visible`` unless one is given."""
    if visible is not _NOT_GIVEN:
        state["visible"] = visible
    return {"id": "btn", "type": "button", "state": state}


def test_offscreen_counts_split_stated_from_unstated() -> None:
    from ui_bridge_mcp.screenshot import _offscreen_counts

    elements = [
        _bare(True, inViewport=False),
        _bare(inViewport=False),
        _bare(None, inViewport=False),
        _bare(False, inViewport=False),
        _bare(inViewport=True),
    ]
    assert _offscreen_counts(elements) == (1, 2)


def test_offscreen_badge_names_unstated_visibility() -> None:
    from ui_bridge_mcp.screenshot import _offscreen_label

    assert _offscreen_label([_bare(True, inViewport=False)]) == "1 off-screen"
    assert (
        _offscreen_label([_bare(inViewport=False)])
        == "0 off-screen (+1 visibility unknown)"
    )
    assert _offscreen_label([_bare(False, inViewport=False)]) is None


@pytest.mark.parametrize("visible", [_NOT_GIVEN, None, True])
def test_annotation_draws_unstated_visibility(visible: Any) -> None:
    from ui_bridge_mcp.screenshot import _should_annotate

    el = _bare(visible, rect={"x": 0, "y": 0, "width": 10, "height": 10})
    assert _should_annotate(el, "all", None, None)


def test_annotation_skips_explicitly_hidden() -> None:
    from ui_bridge_mcp.screenshot import _should_annotate

    el = _bare(False, rect={"x": 0, "y": 0, "width": 10, "height": 10})
    assert not _should_annotate(el, "all", None, None)


@pytest.mark.parametrize("visible", [_NOT_GIVEN, None])
def test_element_formatters_say_visibility_unknown(visible: Any) -> None:
    el = _bare(visible, enabled=True)  # isolate visibility
    summary = agent_view.format_element_summary(el)
    compact = agent_view.format_element_compact(el, "@e1")
    assert "[visibility unknown]" in summary
    assert "hidden" not in summary
    assert "visibility-unknown" in compact
    assert "hidden" not in compact


@pytest.mark.parametrize(("visible", "flagged"), [(True, False), (False, True)])
def test_element_formatters_stated_visibility(visible: bool, flagged: bool) -> None:
    el = _bare(visible, enabled=True)  # isolate visibility
    summary = agent_view.format_element_summary(el)
    compact = agent_view.format_element_compact(el, "@e1")
    assert ("hidden" in summary) is flagged
    assert ("hidden" in compact) is flagged
    assert "unknown" not in summary
    assert "unknown" not in compact


_RECT = {"x": 0, "y": 0, "width": 10, "height": 10}


@pytest.mark.parametrize(
    ("visible", "laid_out"),
    [
        (_NOT_GIVEN, True),
        (None, True),
        (True, True),
        (False, False),
        (0, False),
        ("", False),
    ],
)
def test_layout_input_excludes_only_explicitly_hidden(
    visible: Any, laid_out: bool
) -> None:
    from ui_bridge_mcp.screenshot import _is_laid_out

    assert _is_laid_out(_bare(visible, rect=_RECT)) is laid_out


@pytest.mark.parametrize(
    ("visible", "unmeasured"),
    [
        (_NOT_GIVEN, True),
        (None, True),
        (True, True),
        (False, False),
        (0, False),
        ("", False),
    ],
)
def test_unmeasured_geometry_excludes_only_explicitly_hidden(
    visible: Any, unmeasured: bool
) -> None:
    from ui_bridge_mcp.screenshot import _has_unmeasured_geometry

    assert _has_unmeasured_geometry(_bare(visible)) is unmeasured
