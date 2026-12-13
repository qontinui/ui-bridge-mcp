"""The one place tool families are composed into the served surface.

Each family module exports ``FAMILY``: its ``types.Tool`` entries and the
handler that answers each one. ``compose`` joins them, in ``FAMILIES`` order,
into the list ``list_tools`` serves and the table ``call_tool`` dispatches
through, and refuses at import a duplicate name, a tool nobody answers, or a
handler for a tool nobody lists. A family is added by placing it in
``FAMILIES`` where its tools are served: a family moved out of server.py goes
at the very head, ahead of every family already here (families leave
server.py from the end of its tool list backward), so the served list does
not change; nothing is registered by side effect, so a module that is never
listed here cannot drop its tools silently.
"""

from __future__ import annotations

from collections.abc import Iterable

from mcp import types

from . import (
    ai,
    analysis,
    change_tracking,
    clipboard,
    design,
    forms,
    journey,
    network,
    page,
    page_eval,
    scenes,
    sdk_elements,
    sdk_session,
    snapshot_diff,
    undo,
    visual,
    waiting,
)
from .family import Family, Handler


def compose(
    families: Iterable[Family],
) -> tuple[list[types.Tool], dict[str, Handler]]:
    """The served tool list and dispatch table, in family order.

    Raises ``ValueError`` naming the tool on a duplicate tool name (within or
    across families), a tool with no handler, or a handler with no tool.
    """
    tools: list[types.Tool] = []
    dispatch: dict[str, Handler] = {}
    seen: set[str] = set()
    for family in families:
        listed = [tool.name for tool in family.tools]
        for name in listed:
            if name in seen:
                raise ValueError(f"tool {name!r} is declared twice ({family.name})")
            seen.add(name)
            if name not in family.handlers:
                raise ValueError(f"tool {name!r} has no handler ({family.name})")
        for name in family.handlers:
            if name not in listed:
                raise ValueError(
                    f"handler {name!r} answers no listed tool ({family.name})"
                )
        tools.extend(family.tools)
        dispatch.update(family.handlers)
    return tools, dispatch


# Composed in the order their tools are served. Families move out of server.py
# from the END of its tool list backward, so this list is the served list's tail.
# A new family that was never in server.py (scenes) was placed where it is
# served, straight after the tools server.py declared when it was added; a
# later move goes ahead of it, so it does not move.
FAMILIES: tuple[Family, ...] = (
    sdk_session.FAMILY,
    clipboard.FAMILY,
    forms.FAMILY,
    sdk_elements.FAMILY,
    scenes.FAMILY,
    ai.FAMILY,
    page.FAMILY,
    analysis.FAMILY,
    snapshot_diff.FAMILY,
    visual.FAMILY,
    design.FAMILY,
    waiting.FAMILY,
    network.FAMILY,
    change_tracking.FAMILY,
    undo.FAMILY,
    page_eval.FAMILY,
    journey.FAMILY,
)

TOOLS, DISPATCH = compose(FAMILIES)
