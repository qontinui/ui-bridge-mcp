"""The waiting family: idle status, waits for idle, a signal or targets, and the
stuck-screen diagnosis.

Each tool picks its mode itself: the SDK app when one is connected, otherwise the
runner's own UI.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp import types

from .. import capture
from ..client import UIBridgeClient
from ..results import ToolResult, as_dict, error_result, is_number, text, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="get_idle_status",
        description="""Get the current idle status of the connected app.

Returns whether the app is idle (no pending network requests, DOM mutations,
or loading indicators) along with a per-signal breakdown showing each signal's
state and how long it has been stable.

Automatically detects the connection mode: if an SDK app is connected, queries
the SDK app's idle state; otherwise queries the runner's own UI (control mode).

Use this to check if the app has finished updating after an action (e.g.,
clicking a button, navigating, or submitting a form) before taking a snapshot
or making assertions. This is a non-blocking check — use wait_for_idle if you
need to block until the app settles.

Optionally pass a specific signal name to query just that signal.""",
        inputSchema={
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "enum": ["network", "dom", "loading-indicators"],
                    "description": (
                        "If provided, returns status for only this signal. "
                        "Otherwise returns composite status with all signals."
                    ),
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="wait_for_idle",
        description="""Block until the app is idle (all activity signals are stable).

Waits for network requests to complete, DOM mutations to stop, and loading
indicators to disappear. Returns once ALL signals have been simultaneously
idle for min_stable_ms.

Automatically detects the connection mode: if an SDK app is connected, waits
for the SDK app to become idle; otherwise waits for the runner's own UI.

Use this after triggering an action (click, navigation, form submit) to
ensure the app has fully settled before inspecting the UI. This is the
recommended way to handle async UI updates — prefer this over arbitrary
delays.

You can exclude specific signals if they are not relevant (e.g., exclude
'network' if the app uses long-polling or WebSockets that never fully idle).

Returns the final idle status on success, or an error if the timeout is
reached before the app becomes idle.""",
        inputSchema={
            "type": "object",
            "properties": {
                "timeout": {
                    "type": "number",
                    "description": (
                        "Max time to wait in milliseconds. "
                        "Defaults to 30000 (30 seconds)."
                    ),
                    "default": 30000,
                },
                "min_stable_ms": {
                    "type": "number",
                    "description": (
                        "How long all signals must remain idle before the app is "
                        "considered stable, in milliseconds. Defaults to 500."
                    ),
                    "default": 500,
                },
                "exclude": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["network", "dom", "loading-indicators"],
                    },
                    "description": (
                        "Signal names to ignore when determining idle state. "
                        "Useful when a signal never settles (e.g., long-polling)."
                    ),
                },
            },
            "required": [],
        },
    ),
    types.Tool(
        name="wait_for_signal",
        description="""Block until a specific idle signal is stable.

Unlike wait_for_idle which waits for ALL signals, this waits for just one:
- 'network': All fetch/XHR requests have completed
- 'dom': No DOM mutations for min_stable_ms
- 'loading-indicators': No visible spinners, progress bars, or skeleton screens

Automatically detects the connection mode: if an SDK app is connected, waits
on the SDK app; otherwise waits on the runner's own UI.

Use this when you only care about a specific type of activity. For example,
wait for 'network' after an API call, or wait for 'dom' after a client-side
state update.

Returns the signal's status on success, or an error if the timeout is reached.""",
        inputSchema={
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "enum": ["network", "dom", "loading-indicators"],
                    "description": "The signal to wait for.",
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Max time to wait in milliseconds. "
                        "Defaults to 30000 (30 seconds)."
                    ),
                    "default": 30000,
                },
                "min_stable_ms": {
                    "type": "number",
                    "description": (
                        "How long the signal must remain idle before considered "
                        "stable, in milliseconds. Defaults to 500."
                    ),
                    "default": 500,
                },
            },
            "required": ["signal"],
        },
    ),
    types.Tool(
        name="wait_for_targets",
        description="""Wait for specific targets (signals or CSS selectors) to become idle.

Accepts an array of targets, where each target is either:
- A signal name string: 'network', 'dom', or 'loading-indicators'
- An indicator object: {"indicator": ".my-spinner"} — waits for the CSS
  selector to become hidden/removed

Automatically detects the connection mode: if an SDK app is connected, waits
on the SDK app; otherwise waits on the runner's own UI.

This is useful when you know exactly what to wait for. For example, wait
for a specific loading spinner to disappear, or wait for both network and
a custom loading indicator simultaneously.

Returns when ALL specified targets are idle, or an error if the timeout is
reached.""",
        inputSchema={
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "string",
                                "enum": ["network", "dom", "loading-indicators"],
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "indicator": {
                                        "type": "string",
                                        "description": (
                                            "CSS selector of a loading indicator "
                                            "to watch (e.g., '.spinner', '#loading')."
                                        ),
                                    },
                                },
                                "required": ["indicator"],
                            },
                        ],
                    },
                    "description": (
                        "Array of targets to wait for. Each target is either a "
                        "signal name string or an object with an 'indicator' CSS selector."
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Max time to wait in milliseconds. "
                        "Defaults to 30000 (30 seconds)."
                    ),
                    "default": 30000,
                },
                "min_stable_ms": {
                    "type": "number",
                    "description": (
                        "How long targets must remain idle before considered "
                        "stable, in milliseconds. Defaults to 500."
                    ),
                    "default": 500,
                },
            },
            "required": ["targets"],
        },
    ),
    types.Tool(
        name="diagnose_stuck_screen",
        description="""Diagnose whether the connected app is stuck on a loading screen.

Observes the app for a short window (default 3s) and checks:
- Are loading indicators (spinners, skeletons, progress bars) visible?
- Is the DOM changing (new content being rendered)?
- Are network requests completing or hanging?

Returns a verdict:
- 'stuck': Loading indicators are visible but nothing is changing — the app
  is frozen on a loading screen.
- 'loading': Loading indicators are visible and the DOM is actively changing —
  normal loading in progress.
- 'idle': No loading indicators detected — the app is in a resting state.
- 'unknown': Ambiguous signals.

Includes detailed evidence (what indicators were found, DOM mutation count,
pending network requests) and suggestions for recovery.

Diagnoses the connected SDK app (POST /ui-bridge/sdk/diagnose-stuck). The
runner deleted its own-UI diagnosis route, so with no SDK app connected this
returns an error naming the capture-and-diff alternative.

Use this when:
- The app seems to be taking too long to load
- You suspect the app may be stuck after an action
- You want to verify the app has fully loaded before proceeding""",
        inputSchema={
            "type": "object",
            "properties": {
                "observation_window_ms": {
                    "type": "number",
                    "description": (
                        "How long to observe in milliseconds. Longer = more "
                        "confident. Default: 3000 (3 seconds)."
                    ),
                    "default": 3000,
                },
                "dom_mutation_threshold": {
                    "type": "number",
                    "description": (
                        "Minimum DOM mutations to consider the page 'changing'. "
                        "Fewer than this = static. Default: 3."
                    ),
                    "default": 3,
                },
            },
            "required": [],
        },
    ),
)


def _idle_result(data: Any, mode_label: str, signal: str | None) -> ToolResult:
    """An idle-status answer. No boolean ``idle`` is UNKNOWN, not "Idle: False".

    The browser relay answers nothing at all for a signal it does not know
    (``react/commandHandlers.ts`` getIdleSignalStatus).
    """
    result = as_dict(data)
    idle = result.get("idle")
    if not isinstance(idle, bool):
        target = f"{mode_label}, signal {signal}" if signal else mode_label
        return tool_error(
            f"Idle status UNKNOWN for {target}: the response carried no boolean "
            f"'idle' (got {idle!r})."
        )
    if signal:
        stable = result.get("stableForMs")
        lines = [
            f"Target: {mode_label}",
            f"Signal: {signal}",
            f"Idle: {idle}",
            f"Stable for: {f'{stable}ms' if is_number(stable) else 'UNKNOWN'}",
        ]
        details = result.get("details")
        if details:
            lines.append(f"Details: {json.dumps(details)}")
        return text("\n".join(lines))
    lines = [f"{mode_label} Idle: {idle}", ""]
    signals = as_dict(result.get("signals"))
    if signals:
        lines.append("Signals:")
        for sig_name, sig_info in signals.items():
            if not isinstance(sig_info, dict):
                lines.append(f"  {sig_name}: {sig_info}")
                continue
            sig_idle = sig_info.get("idle")
            status = (
                ("idle" if sig_idle else "busy")
                if isinstance(sig_idle, bool)
                else "UNKNOWN"
            )
            sig_stable = sig_info.get("stableForMs")
            stable_text = f"{sig_stable}ms" if is_number(sig_stable) else "UNKNOWN"
            lines.append(f"  {sig_name}: {status} (stable {stable_text})")
    return text("\n".join(lines))


def _wait_for_targets_result(
    targets: list[Any], data: Any, mode_label: str
) -> ToolResult:
    """Whether every requested target is idle; a target not reported is UNKNOWN.

    The SDK answers a map keyed by target: a signal name, or
    ``indicator:<selector>`` (ui-bridge ``idle/composite-idle.ts`` waitFor) and
    leaves a signal it does not know out. The runner's own UI records a target
    whose wait failed under ``_error`` and also leaves an unknown target out
    (runner ``useNetworkIdleEvents.ts``, case "wait_for_targets"). Neither map
    carries a ``waitedMs``, which the old rendering read as 0.
    """
    result = as_dict(data)
    if result.get("_error"):
        return tool_error(f"Targets wait failed: {result['_error']}")
    idle: list[str] = []
    busy: list[str] = []
    unknown: list[str] = []
    for target in targets:
        key = (
            target
            if isinstance(target, str)
            else f"indicator:{as_dict(target).get('indicator', '?')}"
        )
        status = as_dict(result.get(key)).get("idle")
        if status is True:
            idle.append(key)
        elif status is False:
            busy.append(key)
        else:
            unknown.append(key)
    if busy or unknown:
        problems = []
        if busy:
            problems.append(f"not idle: {', '.join(busy)}")
        if unknown:
            problems.append(
                f"UNKNOWN (the response did not report them): {', '.join(unknown)}"
            )
        return tool_error(
            f"Targets wait{mode_label} did not confirm every target idle; "
            + "; ".join(problems)
        )
    return text(f"All targets idle{mode_label}: {', '.join(idle)}")


async def _get_idle_status(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    signal = arguments.get("signal")
    # Auto-detect mode: use SDK if connected, otherwise control
    sdk_check = await ui_client.sdk_status()
    use_sdk = (
        sdk_check.success and sdk_check.data and sdk_check.data.get("connected", False)
    )
    if use_sdk:
        response = await ui_client.sdk_idle_status(signal=signal)
    else:
        response = await ui_client.control_idle_status(signal=signal)
    if not response.success:
        return error_result(response)
    mode_label = "SDK app" if use_sdk else "Runner"
    return _idle_result(response.data, mode_label, signal)


async def _wait_for_idle(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    timeout = arguments.get("timeout", 30000)
    min_stable_ms = arguments.get("min_stable_ms", 500)
    exclude = arguments.get("exclude")
    # Auto-detect mode: use SDK if connected, otherwise control
    sdk_check = await ui_client.sdk_status()
    use_sdk = (
        sdk_check.success and sdk_check.data and sdk_check.data.get("connected", False)
    )
    if use_sdk:
        response = await ui_client.sdk_wait_for_idle(
            timeout=timeout,
            min_stable_ms=min_stable_ms,
            exclude=exclude,
        )
    else:
        response = await ui_client.control_wait_for_idle(
            timeout=timeout,
            min_stable_ms=min_stable_ms,
            exclude=exclude,
        )
    if not response.success:
        return tool_error(f"Idle wait failed: {response.describe_error()}")
    data = response.data or {}
    waited_ms = data.get("waitedMs", 0)
    mode_label = "SDK app" if use_sdk else "App"
    lines = [f"{mode_label} is idle (waited {waited_ms}ms)"]
    signals = data.get("signals", {})
    if signals:
        for sig_name, sig_info in signals.items():
            if isinstance(sig_info, dict):
                sig_stable = sig_info.get("stableForMs", 0)
                lines.append(f"  {sig_name}: stable {sig_stable}ms")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _wait_for_signal(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    signal = arguments["signal"]
    timeout = arguments.get("timeout", 30000)
    min_stable_ms = arguments.get("min_stable_ms", 500)
    # Auto-detect mode: use SDK if connected, otherwise control
    sdk_check = await ui_client.sdk_status()
    use_sdk = (
        sdk_check.success and sdk_check.data and sdk_check.data.get("connected", False)
    )
    if use_sdk:
        response = await ui_client.sdk_wait_for_signal(
            signal=signal,
            timeout=timeout,
            min_stable_ms=min_stable_ms,
        )
    else:
        response = await ui_client.control_wait_for_signal(
            signal=signal,
            timeout=timeout,
            min_stable_ms=min_stable_ms,
        )
    if not response.success:
        return tool_error(f"Signal wait failed ({signal}): {response.describe_error()}")
    data = response.data or {}
    waited_ms = data.get("waitedMs", 0)
    stable_ms = data.get("stableForMs", 0)
    mode_label = " (SDK)" if use_sdk else ""
    return [
        types.TextContent(
            type="text",
            text=(
                f"Signal '{signal}' is idle{mode_label} "
                f"(waited {waited_ms}ms, stable {stable_ms}ms)"
            ),
        )
    ]


async def _wait_for_targets(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    targets = arguments["targets"]
    timeout = arguments.get("timeout", 30000)
    min_stable_ms = arguments.get("min_stable_ms", 500)
    # Auto-detect mode: use SDK if connected, otherwise control
    sdk_check = await ui_client.sdk_status()
    use_sdk = (
        sdk_check.success and sdk_check.data and sdk_check.data.get("connected", False)
    )
    if use_sdk:
        response = await ui_client.sdk_wait_for_targets(
            targets=targets,
            timeout=timeout,
            min_stable_ms=min_stable_ms,
        )
    else:
        response = await ui_client.control_wait_for_targets(
            targets=targets,
            timeout=timeout,
            min_stable_ms=min_stable_ms,
        )
    if not response.success:
        return tool_error(f"Targets wait failed: {response.describe_error()}")
    mode_label = " (SDK)" if use_sdk else ""
    return _wait_for_targets_result(targets, response.data, mode_label)


async def _diagnose_stuck_screen(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    observation_window_ms = arguments.get("observation_window_ms", 3000)
    dom_mutation_threshold = arguments.get("dom_mutation_threshold", 3)
    # Auto-detect mode
    sdk_check = await ui_client.sdk_status()
    connected = as_dict(sdk_check.data).get("connected") if sdk_check.success else None
    if connected is not True:
        # The runner deleted its own-UI diagnosis route,
        # /ui-bridge/control/diagnose-stuck (qontinui-runner
        # ui_bridge/removed_routes.rs, VISION_STUCK); only the SDK
        # route is served. Calling the deleted route answered 404.
        if sdk_check.success and connected is False:
            mode = "no SDK app is connected"
        elif sdk_check.success:
            mode = (
                "whether an SDK app is connected is UNKNOWN (the SDK "
                "status answer carried no boolean `connected`)"
            )
        else:
            mode = (
                "whether an SDK app is connected is UNKNOWN "
                f"({sdk_check.describe_error()})"
            )
        return tool_error(
            f"Diagnosis not run: {mode}, and the runner no longer "
            "serves a stuck-screen diagnosis of its own UI (the route "
            "was deleted). Connect the SDK app, or capture twice with "
            "POST /ui-bridge/vision/capture and compare the two with "
            "POST /ui-bridge/vision/diff."
        )
    response = await ui_client.sdk_diagnose_stuck(
        observation_window_ms=observation_window_ms,
        dom_mutation_threshold=dom_mutation_threshold,
    )
    if not response.success:
        return tool_error(f"Diagnosis failed: {response.describe_error()}")
    data = response.data or {}
    verdict = data.get("verdict", "unknown")
    confidence = data.get("confidence", 0)
    summary = data.get("summary", "")
    evidence = data.get("evidence", {})
    suggestions = data.get("suggestions", [])
    obs_ms = data.get("observationWindowMs", 0)
    capture_source = data.get("captureSource", "unknown")

    lines = [
        "Stuck Screen Diagnosis (SDK app)",
        f"Verdict: {verdict.upper()} (confidence: {confidence:.0%})",
        "",
        summary,
    ]

    # Evidence section
    lines.append("")
    similarity = evidence.get("screenshotSimilarity")
    if similarity is not None:
        lines.append(
            f"Screenshot similarity: {similarity:.1%} "
            f"(changed: {evidence.get('screenshotChanged', False)})"
        )
    lines.append(f"UI Bridge responsive: {evidence.get('uiBridgeResponsive', False)}")

    indicators = evidence.get("loadingIndicators", [])
    if indicators:
        lines.append(f"Loading indicators ({len(indicators)}):")
        for ind in indicators[:5]:
            ind_type = ind.get("type", "unknown")
            ind_detail = (
                ind.get("selector")
                or ind.get("details")
                or ind.get("element")
                or ind_type
            )
            lines.append(f"  - [{ind_type}] {ind_detail}")
        if len(indicators) > 5:
            lines.append(f"  ... +{len(indicators) - 5} more")

    lines.append(
        f"Network: {'busy' if evidence.get('networkBusy') else 'idle'} "
        f"({evidence.get('pendingNetworkRequests', 0)} pending)"
    )
    lines.append(f"Capture source: {capture_source} | Observation window: {obs_ms}ms")

    if suggestions:
        lines.append("")
        lines.append("Suggestions:")
        for s in suggestions:
            lines.append(f"  - {s}")

    diagnosis_result: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text="\n".join(lines))
    ]

    # Include screenshot as visual evidence: bounded, its MIME type
    # sniffed from its bytes rather than assumed to be PNG.
    screenshot_b64 = data.get("screenshot", "")
    if isinstance(screenshot_b64, str) and screenshot_b64:
        evidence_image, evidence_note = await asyncio.to_thread(
            capture._bounded_image,
            screenshot_b64,
            "only the copy returned here was downscaled, by the MCP",
        )
        if evidence_note is not None:
            diagnosis_result.append(
                types.TextContent(type="text", text=f"Screenshot: {evidence_note}")
            )
        if evidence_image is not None:
            diagnosis_result.append(evidence_image)

    return diagnosis_result


FAMILY = Family(
    "waiting",
    tools=TOOLS,
    handlers={
        "get_idle_status": _get_idle_status,
        "wait_for_idle": _wait_for_idle,
        "wait_for_signal": _wait_for_signal,
        "wait_for_targets": _wait_for_targets,
        "diagnose_stuck_screen": _diagnose_stuck_screen,
    },
)
