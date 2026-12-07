"""One-line rendering of app-supplied values.

A leaf module: ``server`` and ``agent_view`` both render an app's own text
through ``_shown``, and ``server`` imports ``agent_view``, so the renderer lives
here rather than in either of them.
"""

from __future__ import annotations

import re
from typing import Any

from .client import _compact

SHORT_FIELD_LIMIT = 40


# Characters that would break a one-line rendering or the reply's own encoding.
# U+0085, U+2028 and U+2029 end a line for ``str.splitlines`` and survive
# ``ensure_ascii=False``; a lone surrogate is legal JSON text (``"\ud800"``) but
# cannot be written as UTF-8, so it would fail the whole reply at the transport.
_UNSHOWABLE = re.compile(r"[\x85\u2028\u2029\ud800-\udfff]")
# What a JSON text cut mid-escape ends in: a lone backslash, or part of a
# ``\uXXXX``. The leading pairs are whole ``\\`` escapes, which are not a cut.
_CUT_ESCAPE = re.compile(r"(?<!\\)(?:\\\\)*(\\(?:u[0-9a-fA-F]{0,3})?)\Z")


def _visible(text: str) -> str:
    """``text`` with the characters above written as ``\\uXXXX`` escapes."""
    return _UNSHOWABLE.sub(lambda match: f"\\u{ord(match.group()):04x}", text)


def _shown(value: Any, limit: int = SHORT_FIELD_LIMIT) -> str:
    """An app-supplied scalar as ONE line of at most ``limit`` characters.

    The characters ``_visible`` writes as six-character escapes are expanded
    BEFORE the cut, so the bound counts what is shown. A cut never ends inside
    an escape.
    """
    line = _visible(_compact(value, 1 << 62))
    if len(line) <= limit:
        return line
    kept = line[: limit - 1]
    cut = _CUT_ESCAPE.search(kept)
    if cut:
        kept = kept[: cut.start(1)]
    return kept + "\u2026"
