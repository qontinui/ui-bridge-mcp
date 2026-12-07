"""The visual family: annotated, element, baseline, before/after and delta
screenshots, and the visual description.

Ten of the eleven tools capture through POST /ui-bridge/vision/capture, which
cannot capture a monitor, so each of those refuses a ``monitor`` argument first.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

from mcp import types

from .. import runtime
from ..agent_view import RefManager
from ..capture import (
    _LOSSLESS_CONTRACT,
    _annotated_result,
    _capture_frame,
    _capture_target,
    _css_viewport,
    _displayable,
    _encode_delta_locked,
    _image_problem_off_loop,
    _reset_delta_locked,
)
from ..client import UIBridgeClient
from ..results import ToolResult, as_dict, tool_error
from ..screenshot import (
    AnnotationOptions,
    create_before_after,
    crop_to_element,
    diff_screenshots,
    generate_visual_description,
    mime_type_for_format,
)
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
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
)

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


def _refuse_monitor(name: str, arguments: dict[str, Any]) -> ToolResult | None:
    """The refusal for a ``monitor`` argument on a tool that dropped it, else None."""
    if name in _MONITOR_DROPPED_TOOLS and "monitor" in arguments:
        return tool_error(
            f"Error: {name} no longer takes `monitor`: it captures through "
            "POST /ui-bridge/vision/capture, which cannot capture a monitor."
        )
    return None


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


async def _ui_annotated_screenshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    opts = _build_annotation_options(arguments, runtime.ref_manager)
    # Get full snapshot for element positions + modal/viewport context
    snap_resp = await ui_client.control_snapshot()
    if not snap_resp.success:
        return tool_error(f"Error getting snapshot: {snap_resp.describe_error()}")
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
    return await _annotated_result(frame, snap_data, snap_elements, opts, design_data)


async def _sdk_annotated_screenshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target
    opts = _build_annotation_options(arguments, runtime.ref_manager)
    # Get full snapshot
    snap_resp = await ui_client.sdk_snapshot()
    if not snap_resp.success:
        return tool_error(f"Error getting snapshot: {snap_resp.describe_error()}")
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
    return await _annotated_result(frame, snap_data, snap_elements, opts, design_data)


async def _element_screenshot(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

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
        await ui_client.control_snapshot() if is_ui else await ui_client.sdk_snapshot()
    )
    if not snap_resp.success:
        return tool_error(f"Error getting snapshot: {snap_resp.describe_error()}")
    el_snap_data = as_dict(snap_resp.data)
    snap_elements = el_snap_data.get("elements", [])
    target_el = next((e for e in snap_elements if e.get("id") == element_id), None)
    if not target_el:
        return tool_error(f"Element '{element_id}' not found in snapshot.")

    css = _css_viewport(el_snap_data)
    if css is None:
        return tool_error(
            f"Element '{element_id}' crop scale UNKNOWN: the snapshot "
            "reported no viewport, so its CSS rect cannot be placed on "
            "the captured frame."
        )
    # The ui_ tool captures the runner's own window (no target). The
    # frame is lossless so the crop is not a re-encode of a lossy image,
    # and the crop stays client-side: the runner's own `element` crop
    # resolves ids against ITS window's elements, never a target's, and
    # takes no padding. An over-cap frame is read from the runner cache.
    frame = await _capture_frame(ui_client, element_target, contract=_LOSSLESS_CONTRACT)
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
        return tool_error(f"Element '{element_id}' has no bounding rect.")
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


async def _sdk_screenshot_baseline_save(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    key = arguments["baseline_key"]
    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target
    frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
    if not isinstance(frame, dict):
        return frame
    _, baseline_problem = await _image_problem_off_loop(frame["base64"])
    if baseline_problem is not None:
        return tool_error(f"Baseline '{key}' not saved: {baseline_problem}")
    runtime.baseline_store.save_baseline(key, base64.b64decode(frame["base64"]))
    return [types.TextContent(type="text", text=f"Baseline saved: '{key}'")]


async def _sdk_screenshot_baseline_list(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    keys = runtime.baseline_store.list_baselines()
    if not keys:
        return [types.TextContent(type="text", text="No baselines saved.")]
    lines = [f"Saved baselines ({len(keys)}):"]
    for k in keys:
        lines.append(f"  - {k}")
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _sdk_screenshot_diff(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    key = arguments["baseline_key"]
    threshold = arguments.get("threshold", 0.01)
    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target

    baseline_bytes = runtime.baseline_store.get_baseline(key)
    if baseline_bytes is None:
        return tool_error(
            f"No baseline found for '{key}'. Save one first with sdk_screenshot_baseline_save."
        )

    frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
    if not isinstance(frame, dict):
        return frame
    screenshot_b64 = frame["base64"]
    _, diff_problem = await _image_problem_off_loop(screenshot_b64)
    if diff_problem is not None:
        return tool_error(f"Diff not run: the current frame: {diff_problem}")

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


async def _sdk_screenshot_before(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target
    frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
    if not isinstance(frame, dict):
        return frame
    screenshot_b64 = frame["base64"]
    _, before_problem = await _image_problem_off_loop(screenshot_b64)
    if before_problem is not None:
        return tool_error(f"'Before' screenshot not saved: {before_problem}")
    runtime.baseline_store.save_before(base64.b64decode(screenshot_b64))
    return [
        types.TextContent(
            type="text",
            text="'Before' screenshot captured. Perform your action, then call sdk_screenshot_after.",
        )
    ]


async def _sdk_screenshot_after(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    target = _capture_target(arguments, name)
    if not isinstance(target, str):
        return target
    layout = arguments.get("layout", "side-by-side")

    before_bytes = runtime.baseline_store.get_before()
    if before_bytes is None:
        return tool_error(
            "No 'before' screenshot saved. Call sdk_screenshot_before first."
        )

    frame = await _capture_frame(ui_client, target, _LOSSLESS_CONTRACT)
    if not isinstance(frame, dict):
        return frame
    screenshot_b64 = frame["base64"]
    _, after_problem = await _image_problem_off_loop(screenshot_b64)
    if after_problem is not None:
        return tool_error(f"Comparison not run: the 'after' frame: {after_problem}")

    before_b64 = base64.b64encode(before_bytes).decode()

    # Create side-by-side comparison
    comparison_b64 = await asyncio.to_thread(
        create_before_after, before_b64, screenshot_b64, layout=layout
    )

    # Also compute diff
    result = await asyncio.to_thread(diff_screenshots, before_b64, screenshot_b64)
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


async def _sdk_visual_description(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

    snap_resp = await ui_client.sdk_snapshot()
    if not snap_resp.success:
        return tool_error(f"Error getting snapshot: {snap_resp.describe_error()}")
    snap_data = snap_resp.data or {}
    # None (not []) when the snapshot carried no elements array, so the
    # description says UNKNOWN instead of "0 visible".
    raw_elements = snap_data.get("elements")
    snap_elements = raw_elements if isinstance(raw_elements, list) else None
    description = generate_visual_description(snap_elements, snap_data)
    return [types.TextContent(type="text", text=description)]


async def _sdk_screenshot_delta(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    refused = _refuse_monitor(name, arguments)
    if refused is not None:
        return refused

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
        return tool_error(f"Delta frame not used: {frame_problem}")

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
            return [types.TextContent(type="text", text=f"{summary}\n{tile_summary}")]


FAMILY = Family(
    "visual",
    tools=TOOLS,
    handlers={
        "ui_annotated_screenshot": _ui_annotated_screenshot,
        "sdk_annotated_screenshot": _sdk_annotated_screenshot,
        "ui_element_screenshot": _element_screenshot,
        "sdk_element_screenshot": _element_screenshot,
        "sdk_screenshot_baseline_save": _sdk_screenshot_baseline_save,
        "sdk_screenshot_baseline_list": _sdk_screenshot_baseline_list,
        "sdk_screenshot_diff": _sdk_screenshot_diff,
        "sdk_screenshot_before": _sdk_screenshot_before,
        "sdk_screenshot_after": _sdk_screenshot_after,
        "sdk_visual_description": _sdk_visual_description,
        "sdk_screenshot_delta": _sdk_screenshot_delta,
    },
)
