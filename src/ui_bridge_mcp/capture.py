"""Frame, capture and image helpers shared by the screenshot and vision tools."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
from typing import Any

from mcp import types

from . import runtime
from .client import (
    CODE_APP_UNREACHABLE,
    CODE_FRAME_SOURCE_MISSING,
    UIBridgeClient,
    UIBridgeResponse,
    Unknown,
    sniff_image_format,
)
from .results import ToolResult
from .results import as_dict as _as_dict
from .results import is_number as _number
from .results import tool_error as _tool_error
from .screenshot import AnnotationOptions, annotate_screenshot, mime_type_for_format

logger = logging.getLogger(__name__)


# Lossless frames for the tools that compare pixels or crop: a lossy encoding
# would turn its own artifacts into "changes".
_LOSSLESS_CONTRACT = "png_strict"


def _capture_target(arguments: dict[str, Any], tool: str) -> str | ToolResult:
    """The ``target`` an ``sdk_*`` capture tool needs, or the error to return.

    ``POST /ui-bridge/vision/capture`` with no ``target`` captures the runner's
    own window. For a tool that names the SDK app that would be a picture of
    the wrong thing, so the target is required rather than defaulted.
    """
    target = arguments.get("target")
    if isinstance(target, str) and target.strip():
        return target.strip()
    return _tool_error(
        f"Error: {tool} needs `target`: the app or device id the runner captures "
        "(a registered app id, a paired device id, or an adb serial). Without it "
        "the runner would capture its own window, not the SDK app."
    )


async def _capture_frame(
    ui_client: UIBridgeClient,
    target: str | None,
    contract: str | None = None,
) -> dict[str, Any] | ToolResult:
    """An inline ``vision/capture`` frame, or the flagged error to return.

    A lossless (``png_strict``) frame is not resized, so a large or HiDPI
    window passes the runner's inline cap; for those the capture the runner
    already cached is read from the answer's ``hint.url`` instead of failing.
    """
    resp = await ui_client.vision_capture(
        target=target,
        contract=contract,
        follow_oversize=contract == _LOSSLESS_CONTRACT,
    )
    if not resp.success:
        # Diagnosed only for a target, only when the runner answered (a
        # transport failure says nothing about frame sources), and only when
        # the frame was not taken (an oversize capture, or its cache
        # follow-up, failing is not a frame-source failure).
        if (
            target is None
            or resp.capture_taken
            or resp.status is None
            or resp.code == CODE_APP_UNREACHABLE
        ):
            cause = resp.describe_error()
        else:
            cause = await _diagnose_capture_failure(ui_client, target, resp)
        return _tool_error(f"Error getting screenshot: {cause}")
    return _as_dict(resp.data)


# The frame source a runner advertises in ``/health`` ``visionFrameSources``
# once it can capture a WebSocket-transport app over the app's own socket.
_WEBSOCKET_FRAME_SOURCE = "websocket_relay"


# The two diagnosis reads are advisory: they only explain a failure already in
# hand, so they get a short bound rather than the client's 30 s default. A read
# that times out leaves the capability UNKNOWN and the original error stands.
_DIAGNOSIS_READ_TIMEOUT = 5.0


async def _diagnose_capture_failure(
    ui_client: UIBridgeClient, target: str, resp: UIBridgeResponse
) -> str:
    """Why a capture of ``target`` failed, read only AFTER it failed.

    Plan 2026-11-21-vision-capture-cannot-frame-a-websocket-transport-app, D5:
    the capture is never pre-checked, so a successful one costs no extra read.
    A runner build without the ``websocket_relay`` frame source HTTP-GETs a
    WebSocket app's page origin instead of using its socket, and reports
    whatever that GET did, which names the wrong cause; that case is rewritten
    under ``FRAME_SOURCE_MISSING`` into a sentence naming the build. A build
    that has the source keeps its own ``code`` and message. A read that fails
    leaves the capability UNKNOWN, and the original error (its ``[code=…]``
    first) says so after its own words.
    """
    original = resp.describe_error()
    row = await ui_client.registered_app(target, timeout=_DIAGNOSIS_READ_TIMEOUT)
    if isinstance(row, Unknown):
        return f"{original} (runner capability UNKNOWN ({row.reason}))"
    # An absent ``transport`` is read as HTTP on purpose: the runner's
    # ``AppTransport`` defaults to ``Http`` (``app_registry.rs``).
    if row is None or row.get("transport") != "websocket":
        return original
    health = await ui_client.vision_frame_sources(timeout=_DIAGNOSIS_READ_TIMEOUT)
    if isinstance(health, Unknown):
        return f"{original} (runner capability UNKNOWN ({health.reason}))"
    if health.sources is not None and _WEBSOCKET_FRAME_SOURCE in health.sources:
        return original
    build = f" (build {health.build_id})" if health.build_id else ""
    return UIBridgeResponse(
        success=False,
        code=CODE_FRAME_SOURCE_MISSING,
        status=resp.status,
        error=(
            f"the runner{build} cannot capture WebSocket-transport app "
            f"'{target}': its capture route HTTP-GETs the app's page origin "
            "instead of using the app's socket. A runner built from "
            "qontinui-runner origin/main at or after Phase 1 of plan "
            "2026-11-21-vision-capture-cannot-frame-a-websocket-transport-app "
            f"captures it over the app's socket. Runner said: {original}"
        ),
    ).describe_error()


# The longest edge a full-frame-sized image (a frame, a side-by-side
# composite, a diff) is returned at: the long edge the runner's own ``claude``
# contract bounds a capture to.
_OVERSIZE_DISPLAY_LONG_EDGE = 1568


def _displayable(
    b64_png: str, kept: str, fmt: str = "png", quality: int = 85
) -> tuple[str, str | None]:
    """An image for the caller, bounded by its OWN size, whatever its source.

    Any image whose long edge is over ``_OVERSIZE_DISPLAY_LONG_EDGE`` is
    downscaled to it, and the returned note says so; ``kept`` tells the reader
    what was still done at full resolution (it is caller-specific: a diff ran
    its comparison at full size, a delta's first frame ran none). The image's
    own size decides, not the current frame's source: a diff or composite
    built from a stored over-cap baseline or before frame is as large as that
    frame even when the current capture came back inline.

    ``quality`` is the JPEG/WebP re-encode quality: the caller's own when it
    asked for one (the annotated tools' ``quality``), else 85 — what
    ``crop_to_element`` and the runner's ``claude`` contract use.
    """
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64_png))) as img:
        # Decode fully before trusting the header's size: truncated bytes
        # raise here instead of being returned as an image.
        img.load()
        width, height = img.size
        if max(width, height) <= _OVERSIZE_DISPLAY_LONG_EDGE:
            return b64_png, None
        small = img.copy()
    small.thumbnail((_OVERSIZE_DISPLAY_LONG_EDGE, _OVERSIZE_DISPLAY_LONG_EDGE))
    # Re-encoded in the image's own format (``fmt``), so its MIME type holds.
    pil_format = {"jpeg": "JPEG", "webp": "WEBP"}.get(fmt, "PNG")
    if pil_format == "JPEG" and small.mode not in ("RGB", "L"):
        small = small.convert("RGB")
    buf = io.BytesIO()
    if pil_format == "PNG":
        small.save(buf, format=pil_format)
    else:
        small.save(buf, format=pil_format, quality=quality)
    note = (
        f"NOTE: this image is DOWNSCALED to {small.width}x{small.height} from "
        f"{width}x{height} for return (long edge over "
        f"{_OVERSIZE_DISPLAY_LONG_EDGE}px); {kept}."
    )
    return base64.b64encode(buf.getvalue()).decode(), note


def _image_problem(b64: str) -> tuple[str | None, str | None]:
    """``(format, None)`` for a whole PNG/JPEG/WebP image, else ``(None, why)``.

    Decode-only: the format is sniffed from the magic bytes and the image is
    fully decoded (``load()``), so non-image or truncated bytes are caught
    before anything stores, compares or returns them. Nothing is resized.
    """
    from PIL import Image

    try:
        raw = base64.b64decode(b64)
    except ValueError:
        raw = b""
    fmt = sniff_image_format(raw[:16])
    if fmt is None:
        return None, (
            "The image's format is UNKNOWN (its bytes are not PNG, JPEG or "
            "WebP), so it is not used."
        )
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
    except Exception as e:  # PIL raises several types for undecodable bytes
        return None, (
            f"The {fmt} image could not be decoded ({type(e).__name__}), so it "
            "is not used."
        )
    return fmt, None


# The delta encoder keeps the previous frame's tiles; its encode runs in a
# worker thread, so two concurrent calls are serialised here rather than left
# to interleave their reads and writes of that state.
_DELTA_ENCODE_LOCK = threading.Lock()


def _encode_delta_locked(b64: str) -> dict[str, Any]:
    """``delta_encoder.encode_delta`` under ``_DELTA_ENCODE_LOCK``."""
    with _DELTA_ENCODE_LOCK:
        return runtime.delta_encoder.encode_delta(b64)


def _reset_delta_locked() -> None:
    """``delta_encoder.reset`` under the same lock as the encode.

    A reset taken outside it could land mid-encode, and that encode's final
    write of the previous-frame tiles would then undo the reset.
    """
    with _DELTA_ENCODE_LOCK:
        runtime.delta_encoder.reset()


async def _image_problem_off_loop(b64: str) -> tuple[str | None, str | None]:
    """``_image_problem`` in a worker thread.

    The full decode of a large frame is CPU work measured in tens of
    milliseconds or more; run on the event loop it stalls every other request
    the server is handling. Every async caller uses this, not the bare helper.
    """
    return await asyncio.to_thread(_image_problem, b64)


def _bounded_image(b64: str, kept: str) -> tuple[types.ImageContent | None, str | None]:
    """A producer's own base64 image, bounded, with its sniffed MIME type.

    Its format is read from its magic bytes, not assumed: an UNKNOWN format,
    or bytes that do not decode, return no image and a note saying why. A
    decodable image over the 1568px bound is downscaled (``_displayable``).
    """
    fmt, problem = _image_problem(b64)
    if fmt is None:
        return None, problem
    try:
        data, note = _displayable(b64, kept, fmt=fmt)
    except Exception as e:  # PIL raises several types when a re-encode fails
        logger.exception("bounding a %s image for return failed", fmt)
        return None, (
            f"The {fmt} image decoded but could not be bounded for return "
            f"({type(e).__name__}), so it is not returned."
        )
    return (
        types.ImageContent(type="image", data=data, mimeType=mime_type_for_format(fmt)),
        note,
    )


def _unknown_format_text(frame: dict[str, Any], what: str) -> str:
    """Why a frame of UNKNOWN format is not returned as an image."""
    return (
        f"{what}: the frame's image format is UNKNOWN (its bytes are not PNG, "
        "JPEG or WebP), so it is not "
        f"returned as an image. Size {frame.get('width', '?')}x"
        f"{frame.get('height', '?')}px, runner cache key "
        f"{frame.get('sha256') or 'unknown'}."
    )


def _css_viewport(snapshot: dict[str, Any]) -> tuple[int, int] | None:
    """The CSS size element rects are measured in, or ``None`` when UNKNOWN.

    Only the snapshot's own viewport says it. The frame's pixel size does not:
    a capture contract may downscale the frame, and a HiDPI frame is larger
    than its CSS size, so defaulting to it would draw at the wrong scale.
    """
    viewport = _as_dict(snapshot.get("viewport"))
    width = viewport.get("viewportWidth")
    height = viewport.get("viewportHeight")
    if _number(width) and _number(height) and width > 0 and height > 0:
        return int(width), int(height)
    return None


def _frame_format(frame: dict[str, Any]) -> str | None:
    """The frame's image format, read from its own magic bytes ONLY.

    The runner's ``format`` field is never used: bytes that match no known
    magic are UNKNOWN (``None``) whatever the field says, so non-image bytes
    are never labelled ``image/png``.
    """
    try:
        head = base64.b64decode(str(frame.get("base64", ""))[:64])
    except ValueError:
        head = b""
    return sniff_image_format(head)


async def _annotated_result(
    frame: dict[str, Any],
    snap_data: dict[str, Any],
    snap_elements: list[dict[str, Any]],
    opts: AnnotationOptions,
    design_data: list[dict[str, Any]] | None,
) -> ToolResult:
    """The annotated frame, or the plain one when the scale is UNKNOWN.

    A frame of UNKNOWN format is an error, as it is for ``sdk_screenshot``:
    it can be neither annotated nor returned as an image.

    The compositing stays on the event loop: ``annotate_screenshot`` writes
    the shared ref manager, which is not thread-safe. The bounding re-encode
    after it touches no shared state, so it runs in a worker thread like
    every other ``_displayable`` bound.
    """
    fmt = _frame_format(frame)
    if fmt is None:
        return _tool_error(_unknown_format_text(frame, "Annotated screenshot"))
    css = _css_viewport(snap_data)
    if css is None:
        scale_note = (
            "Annotation scale UNKNOWN: the snapshot reported no viewport, so "
            "element rects cannot be placed on the "
            f"{frame['width']}x{frame['height']}px frame."
        )
        return [
            types.TextContent(
                type="text",
                text=f"{scale_note} Returning the plain frame, unannotated.",
            ),
            types.ImageContent(
                type="image",
                data=frame["base64"],
                mimeType=mime_type_for_format(fmt),
            ),
        ]
    annotated_b64 = annotate_screenshot(
        frame["base64"],
        snap_elements,
        css[0],
        css[1],
        runtime.ref_manager,
        options=opts,
        snapshot=snap_data,
        design_data=design_data,
    )
    # A scale up to 2.0 can double the frame; the 1568px bound holds here too.
    annotated_b64, annotated_note = await asyncio.to_thread(
        _displayable,
        annotated_b64,
        "annotation was drawn at full resolution",
        fmt=opts.format,
        quality=opts.quality,
    )
    result: list[types.TextContent | types.ImageContent] = [
        types.ImageContent(
            type="image",
            data=annotated_b64,
            mimeType=mime_type_for_format(opts.format),
        )
    ]
    if opts.mode == "accessibility":
        result.insert(
            0,
            types.TextContent(
                type="text",
                text="Accessibility overlay applied. Focus order numbers, "
                "touch target warnings (orange), and missing label indicators "
                "(pink) are drawn on the image.",
            ),
        )
    if annotated_note is not None:
        result.insert(0, types.TextContent(type="text", text=annotated_note))
    return result


def _native_capture_result(data: dict[str, Any]) -> ToolResult | None:
    """The runner's own-UI snapshot fallback, which carries no element tree.

    With its UI Bridge SDK not connected, the runner answers a control snapshot
    with a window capture, ``{source: "native_capture", elements: [], reason,
    screenshot}`` (runner ``ui_bridge/elements.rs``). That empty list is not
    "no elements": the element tree is UNKNOWN. ``None`` for any other snapshot.
    """
    if data.get("source") != "native_capture":
        return None
    text = (
        "No element tree: the runner's UI Bridge SDK was not connected, so the "
        "runner answered with a capture of its window instead."
    )
    if data.get("reason"):
        text += f"\n  Reason: {data['reason']}"
    screenshot = data.get("screenshot")
    images: list[types.ImageContent] = []
    if isinstance(screenshot, str) and screenshot:
        image, note = _bounded_image(
            screenshot, "the runner captured its window at full resolution"
        )
        if note is not None:
            text += f"\n  {note}"
        if image is not None:
            images.append(image)
    return _tool_error(text, images)
