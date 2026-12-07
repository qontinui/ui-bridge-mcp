"""The network family: recent and in-flight requests, and waiting for one.

Each tool exists twice: ``ui_*`` reads the runner's own UI (Control mode), and
``sdk_*`` reads the connected SDK app.
"""

from __future__ import annotations

from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..results import ToolResult, as_dict, error_result, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_network_requests",
        description="""List recent network requests from the connected SDK app.

Shows API calls made by the app with their status, response codes, and timing.
Use this to debug API issues, verify that the correct endpoints are being called,
or check for failed requests after an action.

Supports filtering by status (in-flight, completed, failed, cancelled),
HTTP method, URL substring, and failures-only mode.""",
        inputSchema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": (
                        "Filter by status: in-flight, completed, failed, cancelled."
                    ),
                },
                "method": {
                    "type": "string",
                    "description": ("Filter by HTTP method (GET, POST, etc.)."),
                },
                "url_pattern": {
                    "type": "string",
                    "description": "Filter by URL substring match.",
                },
                "failures_only": {
                    "type": "boolean",
                    "description": (
                        "Only show failed requests (4xx/5xx/network errors)."
                    ),
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of results.",
                    "default": 50,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="ui_network_requests",
        description="""List recent network requests from the runner's own UI (Control mode).

Same as sdk_network_requests but for the runner's React frontend.
Shows API calls with status, response codes, and timing.""",
        inputSchema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": (
                        "Filter by status: in-flight, completed, failed, cancelled."
                    ),
                },
                "method": {
                    "type": "string",
                    "description": ("Filter by HTTP method (GET, POST, etc.)."),
                },
                "url_pattern": {
                    "type": "string",
                    "description": "Filter by URL substring match.",
                },
                "failures_only": {
                    "type": "boolean",
                    "description": (
                        "Only show failed requests (4xx/5xx/network errors)."
                    ),
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of results.",
                    "default": 50,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_network_requests_in_flight",
        description="""Show currently in-flight network requests in the connected SDK app.

Returns only requests that are currently pending (not yet completed).
Useful for seeing what API calls are still waiting for a response.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="ui_network_requests_in_flight",
        description="""Show currently in-flight network requests in the runner's own UI (Control mode).

Same as sdk_network_requests_in_flight but for the runner's React frontend.
Returns only requests that are currently pending.""",
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    types.Tool(
        name="sdk_wait_for_network_request",
        description="""Wait for a network request matching the given criteria to complete in the SDK app.

Useful after clicking a button to wait for the resulting API call to finish.
You can match by URL substring and/or HTTP method. Returns the matched request
details once it completes, or an error if the timeout is reached.""",
        inputSchema={
            "type": "object",
            "properties": {
                "url_pattern": {
                    "type": "string",
                    "description": "URL substring to match.",
                },
                "method": {
                    "type": "string",
                    "description": "HTTP method to match.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in milliseconds.",
                    "default": 30000,
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="ui_wait_for_network_request",
        description="""Wait for a network request matching the given criteria to complete in the runner's own UI.

Same as sdk_wait_for_network_request but for the runner's React frontend (Control mode).
Returns the matched request details once it completes, or an error on timeout.""",
        inputSchema={
            "type": "object",
            "properties": {
                "url_pattern": {
                    "type": "string",
                    "description": "URL substring to match.",
                },
                "method": {
                    "type": "string",
                    "description": "HTTP method to match.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in milliseconds.",
                    "default": 30000,
                },
            },
            "required": [],
        },
    ),
)


def _format_network_requests_response(data: dict[str, Any] | None) -> str:
    """Format network requests response into LLM-readable text."""
    if not data:
        return "No network request data available."

    requests = data.get("requests", [])
    if not requests:
        return "No network requests recorded."

    in_flight = [r for r in requests if r.get("status") == "in-flight"]
    completed = [r for r in requests if r.get("status") != "in-flight"]

    lines: list[str] = [f"Network Requests: {len(requests)} total"]
    if in_flight:
        lines.append(f"  In-flight: {len(in_flight)}")
    if completed:
        lines.append(f"  Completed: {len(completed)}")
    lines.append("")

    if in_flight:
        lines.append("IN-FLIGHT:")
        for req in in_flight:
            method = req.get("method", "?")
            url = req.get("url", "?")
            lines.append(f"  [IN-FLIGHT] {method} {url}")
            req_id = req.get("requestId") or req.get("id")
            if req_id:
                lines.append(f"    Request ID: {req_id}")
        lines.append("")

    if completed:
        lines.append("COMPLETED:")
        for req in completed:
            status = req.get("status", "?").upper()
            method = req.get("method", "?")
            url = req.get("url", "?")
            status_code = req.get("statusCode") or req.get("status_code")
            duration = req.get("durationMs") or req.get("duration_ms")

            status_parts = [f"[{status}]", method, url]
            if status_code is not None:
                status_parts.append(f"\u2192 {status_code}")
            if duration is not None:
                status_parts.append(f"({duration}ms)")
            lines.append(f"  {' '.join(status_parts)}")

            req_id = req.get("requestId") or req.get("id")
            if req_id:
                lines.append(f"    Request ID: {req_id}")
            error = req.get("error")
            if error:
                lines.append(f"    Error: {error}")

    return "\n".join(lines)


def _format_network_entry(entry: dict[str, Any]) -> str:
    """Render the SDK's ``NetworkRequestEntry`` (ui-bridge ``network/types.ts``)."""
    request = as_dict(entry.get("request"))
    response = as_dict(entry.get("response"))
    parts = [
        f"[{str(request.get('status') or '?').upper()}]",
        str(request.get("method", "?")),
        str(request.get("url", "?")),
    ]
    if response.get("statusCode") is not None:
        parts.append(f"\u2192 {response['statusCode']}")
    if response.get("durationMs") is not None:
        parts.append(f"({response['durationMs']}ms)")
    lines = [f"Matched request: {' '.join(parts)}"]
    request_id = entry.get("requestId") or request.get("id")
    if request_id:
        lines.append(f"  Request ID: {request_id}")
    if entry.get("error"):
        lines.append(f"  Error: {entry['error']}")
    return "\n".join(lines)


def _format_relayed_request(request: dict[str, Any]) -> str:
    """Render the browser relay's tracked request, whose ``status`` is the HTTP code."""
    parts = [str(request.get("method", "?")), str(request.get("url", "?"))]
    if request.get("status") is not None:
        status_text = request.get("statusText")
        parts.append(
            f"\u2192 {request['status']}" + (f" {status_text}" if status_text else "")
        )
    if request.get("duration") is not None:
        parts.append(f"({request['duration']}ms)")
    lines = [f"Matched request: {' '.join(parts)}"]
    if request.get("id"):
        lines.append(f"  Request ID: {request['id']}")
    if request.get("error"):
        lines.append(f"  Error: {request['error']}")
    return "\n".join(lines)


def _network_wait_result(data: Any) -> ToolResult:
    """A wait-for-network-request answer: the matched request, or a timeout.

    - The SDK answers ``{entry, timedOut}`` (``WaitForRequestResult``, ui-bridge
      ``network/types.ts``). ``timedOut: true`` with an ``entry`` means a
      matching request was still in flight when the wait ended (``network/
      tracker.ts`` waitForRequest); no match at all throws, which reaches the
      tool as a failed request.
    - The browser relay answers ``{request}`` or ``{timedOut: true}`` (``react/
      commandHandlers.ts`` waitForNetworkRequest).
    """
    result = as_dict(data)
    entry = result.get("entry")
    if result.get("timedOut") is True:
        lines = ["Wait timed out: no matching request completed in time."]
        in_flight = as_dict(entry).get("request")
        if isinstance(in_flight, dict):
            lines.append(
                "  Still in flight when the wait ended: "
                f"{in_flight.get('method', '?')} {in_flight.get('url', '?')}"
            )
        return tool_error("\n".join(lines))
    if isinstance(entry, dict):
        return [types.TextContent(type="text", text=_format_network_entry(entry))]
    relayed = result.get("request")
    if isinstance(relayed, dict):
        return [types.TextContent(type="text", text=_format_relayed_request(relayed))]
    return [
        types.TextContent(
            type="text",
            text=(
                "Wait completed, but the response named no request, so which "
                "request matched is UNKNOWN."
            ),
        )
    ]


async def _sdk_network_requests(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    status = arguments.get("status")
    method = arguments.get("method")
    url_pattern = arguments.get("url_pattern")
    failures_only = arguments.get("failures_only", False)
    limit = arguments.get("limit", 50)
    response = await ui_client.sdk_network_requests(
        status=status,
        method=method,
        url_pattern=url_pattern,
        failures_only=failures_only,
        limit=limit,
    )
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=_format_network_requests_response(response.data),
        )
    ]


async def _ui_network_requests(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    status = arguments.get("status")
    method = arguments.get("method")
    url_pattern = arguments.get("url_pattern")
    failures_only = arguments.get("failures_only", False)
    limit = arguments.get("limit", 50)
    response = await ui_client.control_network_requests(
        status=status,
        method=method,
        url_pattern=url_pattern,
        failures_only=failures_only,
        limit=limit,
    )
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=_format_network_requests_response(response.data),
        )
    ]


async def _sdk_network_requests_in_flight(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.sdk_network_requests_in_flight()
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=_format_network_requests_response(response.data),
        )
    ]


async def _ui_network_requests_in_flight(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    response = await ui_client.control_network_requests_in_flight()
    if not response.success:
        return error_result(response)
    return [
        types.TextContent(
            type="text",
            text=_format_network_requests_response(response.data),
        )
    ]


async def _sdk_wait_for_network_request(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    url_pattern = arguments.get("url_pattern")
    method = arguments.get("method")
    timeout = arguments.get("timeout", 30000)
    response = await ui_client.sdk_wait_for_network_request(
        url_pattern=url_pattern,
        method=method,
        timeout=timeout,
    )
    if not response.success:
        return tool_error(f"Network request wait failed: {response.describe_error()}")
    return _network_wait_result(response.data)


async def _ui_wait_for_network_request(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    url_pattern = arguments.get("url_pattern")
    method = arguments.get("method")
    timeout = arguments.get("timeout", 30000)
    response = await ui_client.control_wait_for_network_request(
        url_pattern=url_pattern,
        method=method,
        timeout=timeout,
    )
    if not response.success:
        return tool_error(f"Network request wait failed: {response.describe_error()}")
    return _network_wait_result(response.data)


FAMILY = Family(
    "network",
    tools=TOOLS,
    handlers={
        "sdk_network_requests": _sdk_network_requests,
        "ui_network_requests": _ui_network_requests,
        "sdk_network_requests_in_flight": _sdk_network_requests_in_flight,
        "ui_network_requests_in_flight": _ui_network_requests_in_flight,
        "sdk_wait_for_network_request": _sdk_wait_for_network_request,
        "ui_wait_for_network_request": _ui_wait_for_network_request,
    },
)
