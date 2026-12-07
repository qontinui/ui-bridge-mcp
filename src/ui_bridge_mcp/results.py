"""What a tool call returns: an answer, or a failure flagged ``isError``.

Every tool family builds its replies from these, so a failure is flagged the
same way whichever module answered. It also holds the readers that take a
producer's JSON payload apart: a wrong-shaped value reads as empty, and a bool
is never a number.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeGuard

from mcp import types

from .client import UIBridgeResponse

# What a tool returns: content blocks for an answer, or a CallToolResult that
# carries the protocol's isError flag for a failure (see ``tool_error``).
ToolResult = list[types.TextContent | types.ImageContent] | types.CallToolResult


def tool_error(
    text: str, images: Sequence[types.ImageContent] = ()
) -> types.CallToolResult:
    """A failed tool call, flagged as one; ``images`` ride along after the text.

    The MCP spec reports a tool's own failure inside the result with
    ``isError: true``, so a client can tell a failure from an answer without
    parsing text. A plain content list always reaches the client as
    ``isError: false``, and so did every failure here until 2026-10-13.

    Use this when the tool could not do what was asked: the runner or app was
    unreachable or answered with a failure, an argument was missing or bad, a
    precondition was unmet, a referenced thing was not there, or a wait timed
    out. An answer that happens to be empty (no matches, an empty clipboard, no
    changes) is still an answer and is not an error.
    """
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text), *images], isError=True
    )


def error_result(
    response: UIBridgeResponse, prefix: str = "Error"
) -> types.CallToolResult:
    """Tool result for a failed UI Bridge call, flagged ``isError: true``.

    Carries the typed ``code`` and HTTP ``status`` (see
    ``UIBridgeResponse.describe_error``) so the MCP consumer can branch on the
    cause instead of parsing English.
    """
    return tool_error(f"{prefix}: {response.describe_error()}")


def text(text: str) -> list[types.TextContent | types.ImageContent]:
    """An answer: one text block."""
    return [types.TextContent(type="text", text=text)]


# Reading a JSON payload: a value of the wrong shape reads as empty, never as
# a crash, and a bool is never a number.


def as_dict(data: Any) -> dict[str, Any]:
    """``data`` when it is a JSON object, else an empty one."""
    return data if isinstance(data, dict) else {}


def as_list(data: Any) -> list[Any]:
    """``data`` when it is a JSON array, else an empty one."""
    return data if isinstance(data, list) else []


def code_tag(code: Any) -> str:
    """A ``[code=...]`` prefix for a producer's own failure code, if it sent one."""
    return f"[code={code}] " if isinstance(code, str) and code else ""


def is_number(value: Any) -> TypeGuard[int | float]:
    """``value`` is a JSON number (a bool is not)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def count_or_unknown(value: Any) -> str:
    """A count the producer sent, or ``unknown`` — never a defaulted zero."""
    return str(value) if is_number(value) else "unknown"
