"""The AI family: natural-language search, action and assertion.

``sdk_ai_search`` and ``sdk_find`` locate elements by description;
``sdk_ai_execute`` runs a natural-language instruction and ``sdk_ai_assert``
checks a statement about the page. Each reads the producer's own verdict
field, so a failure inside a success envelope is never reported as a pass.
"""

from __future__ import annotations

from typing import Any

from mcp import types

from ..agent_view import format_action_error_info, format_element_summary
from ..client import AI_ASSERT_STATES, UNKNOWN_CODES, UIBridgeClient
from ..elements import stated_content_role
from ..results import ToolResult, as_dict, code_tag, error_result, tool_error
from .family import Family

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_ai_search",
        description="""Search for elements by natural language description.

Finds elements matching a text description using AI.
Example: 'the login button' or 'email input field'

Supports optional content filters to narrow results to specific content types.""",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Natural language description of the element to find",
                },
                "content_role": {
                    "type": "string",
                    "enum": [
                        "heading",
                        "body-text",
                        "list-item",
                        "table-cell",
                        "table-header",
                        "label",
                        "caption",
                        "quote",
                        "code",
                        "badge",
                        "status",
                        "metric",
                        "description",
                        "navigation",
                        "generic",
                    ],
                    "description": (
                        "Filter results to elements with this content role. "
                        "Example: 'metric' to find only metric/statistic values."
                    ),
                },
                "content_types": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "heading",
                            "paragraph",
                            "list-item",
                            "table-cell",
                            "table-header",
                            "label",
                            "caption",
                            "blockquote",
                            "code-block",
                            "badge",
                            "status-message",
                            "metric-value",
                            "description-text",
                            "nav-text",
                            "content-generic",
                        ],
                    },
                    "description": (
                        "Filter results to elements matching these content types. "
                        "Example: ['heading', 'badge'] to only search headings and badges."
                    ),
                },
            },
            "required": ["text"],
        },
    ),
    types.Tool(
        name="sdk_find",
        description="""Find an element by natural language description with spatial and relational context.

More powerful than sdk_ai_search — handles spatial references, container scoping,
ordinals, state filters, and auto-detects active modals.

Examples:
- "close button near Terminal 1 tab"
- "email input in the login form"
- "the third row in the table"
- "disabled save button"
- "save button" (when a modal is open, auto-prefers the modal's save button)

Returns: element ID, confidence, match reasons, and alternatives for disambiguation.""",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural language element description. "
                        "Supports spatial refs ('near X', 'above Y'), "
                        "containers ('in the form'), ordinals ('third item'), "
                        "and state filters ('disabled button')."
                    ),
                },
                "context": {
                    "type": "string",
                    "description": "Optional context hint (e.g., 'in the dialog', 'sidebar')",
                },
                "confidence_threshold": {
                    "type": "number",
                    "description": "Minimum confidence threshold 0-1 (default: 0.5)",
                },
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="sdk_ai_execute",
        description="""Execute an action by natural language instruction.

Interprets the instruction and performs the appropriate action.
Example: 'click the Submit button' or 'type hello into the search field'""",
        inputSchema={
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Natural language instruction to execute",
                },
            },
            "required": ["instruction"],
        },
    ),
    types.Tool(
        name="sdk_ai_assert",
        description="""Assert that an element is in a state.

Finds the element by ID or description and checks the state. A failed
assertion returns an error carrying the SDK's failure reason and code. An
assertion the SDK could not measure returns an UNKNOWN error naming its
UnknownCode: it is neither a pass nor a failure of the page.
Example: assert 'error message' is 'hidden'

With no SDK app connected, the runner checks its own UI instead, and reads
the assertion as a sentence: a description containing "no", "not" or a state
word can then be read as a different assertion.""",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Element ID or description to find",
                },
                "state": {
                    "type": "string",
                    "enum": list(AI_ASSERT_STATES),
                    "description": "State to assert (default: exists)",
                },
            },
            "required": ["text"],
        },
    ),
)


# Labels the two-state arm's verdicts: an SDK that predates the three-state
# ``outcome`` reports only a boolean, so it cannot say "I could not measure".
TWO_STATE = "two-state SDK: it cannot report unknown"


def _assertion_result(text: str, state: str, data: Any) -> ToolResult:
    """sdk_ai_assert's verdict, read from the SDK's own three-state ``outcome``.

    Every verdict arrives inside a success envelope (ui-bridge ``ai/
    assertions.ts`` assert; ``server/handlers.ts`` aiAssert; ``AssertionResult``
    in ``ai/types.ts``): ``outcome`` is ``passed``, ``failed`` or ``unknown``,
    with ``code`` (an ``UnknownCode``) present iff it is ``unknown``. Only
    ``passed`` is a pass: ``unknown`` means the check could not measure what it
    judges, which is neither a pass nor a failure of the page.

    The legacy arms are this plan's one shim (plan
    2026-11-06-no-verification-instrument-reads-an-absence-as-a-pass): the
    shipped SDKs (both apps pinned ^0.74 at 2026-12-12) send ``outcome: 'unmeasured'`` with
    ``unmeasured: {code, detail}`` and ``passed: false``, which renders UNKNOWN,
    never failed; and an SDK older still sends only the boolean ``passed``,
    which renders as that two-state SDK's verdict, labelled so. Phase 5b
    deletes the ``unmeasured`` and boolean-``passed`` arms once both apps pin
    the three-state SDK.
    """
    result = as_dict(data)
    stated = f"'{text}' {AI_ASSERT_STATES[state].claim}"
    outcome = result.get("outcome")
    if outcome is None:
        return _two_state_result(result, stated)
    if outcome == "passed":
        return [types.TextContent(type="text", text=f"Assertion passed: {stated}")]
    if outcome == "failed":
        return _failed_assertion(
            result, f"Assertion failed: {_failure_prefix(result)}", stated
        )
    if outcome in ("unknown", "unmeasured"):
        return _unknown_assertion(result, stated)
    return tool_error(
        f"Assertion result UNKNOWN: expected {stated}, but the response carried "
        f"an outcome this server does not know (got {outcome!r}). This is not a pass."
    )


def _two_state_result(result: dict[str, Any], stated: str) -> ToolResult:
    """The verdict of an SDK that predates ``outcome`` (Phase 5b deletes it)."""
    passed = result.get("passed")
    if passed is True:
        return [
            types.TextContent(
                type="text", text=f"Assertion passed ({TWO_STATE}): {stated}"
            )
        ]
    if passed is not False:
        return tool_error(
            f"Assertion result UNKNOWN: expected {stated}, but the response "
            f"carried neither an 'outcome' nor a boolean 'passed' (got "
            f"{passed!r}). This is not a pass."
        )
    return _failed_assertion(
        result, f"Assertion failed ({TWO_STATE}): {_failure_prefix(result)}", stated
    )


def _failure_prefix(result: dict[str, Any]) -> str:
    return code_tag(result.get("failureCode"))


def _failed_assertion(result: dict[str, Any], head: str, stated: str) -> ToolResult:
    lines = [f"{head}expected {stated}"]
    for label, key in (
        ("Reason", "failureReason"),
        ("Actual", "actual"),
        ("Suggestion", "suggestion"),
    ):
        value = result.get(key)
        if value is not None and value != "":
            lines.append(f"  {label}: {value}")
    return tool_error("\n".join(lines))


def _unknown_code(result: dict[str, Any]) -> tuple[str, str]:
    """The ``UnknownCode`` and detail of an unknown verdict.

    Three-state: top-level ``code`` and ``unknownDetail``. Legacy
    ``unmeasured`` (Phase 5b deletes it): ``unmeasured.code`` /
    ``unmeasured.detail``. A missing code renders as
    ``absent``; one outside ``UNKNOWN_CODES`` is flagged, never dropped.
    """
    unmeasured = result.get("unmeasured")
    legacy = unmeasured if isinstance(unmeasured, dict) else {}
    code = result.get("code")
    if not (isinstance(code, str) and code):
        code = legacy.get("code")
    detail = (
        result.get("unknownDetail")
        or legacy.get("detail")
        or result.get("failureReason")
    )
    detail_text = detail if isinstance(detail, str) and detail else ""
    if not (isinstance(code, str) and code):
        return "absent", detail_text
    if code not in UNKNOWN_CODES:
        return f"{code} [not an UnknownCode this server knows]", detail_text
    return code, detail_text


def _unknown_assertion(result: dict[str, Any], stated: str) -> ToolResult:
    code, detail = _unknown_code(result)
    lines = [
        f"Assertion result UNKNOWN [code={code}]: expected {stated}, but the SDK "
        f"could not measure it. This is not a pass, and not a failure of the page."
    ]
    if detail:
        lines.append(f"  Reason: {detail}")
    suggestion = result.get("suggestion")
    if isinstance(suggestion, str) and suggestion:
        lines.append(f"  Suggestion: {suggestion}")
    return tool_error("\n".join(lines))


def _nl_action_result(instruction: str, data: Any) -> ToolResult:
    """sdk_ai_execute's outcome, read from the action result's own ``success``.

    A failed action arrives as ``{success: true, data: {success: false, error,
    errorCode}}``: the request worked, the action did not (``NLActionResponse``
    in ui-bridge ``ai/types.ts``; ``server/handlers.ts`` aiExecute answers
    ``success(result)`` whatever the result says). The client reports that
    shape as a failed request (``UIBridgeClient._request``), so what reaches
    here either says ``success: true`` or says nothing.
    """
    result = as_dict(data)
    outcome = result.get("success")
    if outcome is True:
        text = f"Executed: {instruction}" + format_action_error_info(result)
        return [types.TextContent(type="text", text=text)]
    return tool_error(
        f"Action outcome UNKNOWN for '{instruction}': the response carried no "
        f"boolean 'success' (got {outcome!r}). This is not a success."
    )


async def _sdk_ai_search(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    text = arguments["text"]
    content_role = arguments.get("content_role")
    content_types = arguments.get("content_types")
    response = await ui_client.sdk_ai_search(
        text,
        content_role=content_role,
        content_types=content_types,
    )
    if not response.success:
        return error_result(response)
    # ui-bridge ai/types.ts SearchResponse: `results` is a list of
    # SearchResult {element, confidence, matchReasons}. An absent
    # `results` is UNKNOWN, not "no elements found".
    results = as_dict(response.data).get("results")
    if not isinstance(results, list):
        return tool_error(
            f"Search result UNKNOWN for '{text}': the response carried no "
            f"`results` list (got {type(results).__name__}). This is not "
            "'no elements found'."
        )
    # A result with no element object cannot be shown or filtered. The
    # readable ones are still an answer, but the count of the rest is
    # always said, and an answer made only of them is UNKNOWN.
    readable = [
        (r["element"], r.get("confidence"))
        for r in results
        if isinstance(r, dict) and isinstance(r.get("element"), dict)
    ]
    unreadable = len(results) - len(readable)
    if unreadable and not readable:
        return tool_error(
            f"Search result UNKNOWN for '{text}': {unreadable} result(s) "
            "carried no readable element. This is not 'no elements found'."
        )

    # Client-side content filtering as fallback until SDK handlers
    # support the contentRole/contentTypes parameters natively. The
    # role is read the way the SDK reads it; an element whose
    # contentMetadata is malformed cannot be judged, and is counted
    # rather than read as a non-match.
    ct_set = set(content_types or [])
    hits: list[tuple[dict[str, Any], Any]] = []
    unjudged = 0
    for el, conf in readable:
        if content_role or ct_set:
            known, role = stated_content_role(el)
            # Under content_types the element's own type can prove a
            # match whatever its role says.
            el_type = el.get("type")
            type_proves = isinstance(el_type, str) and el_type in ct_set
            if not known and (content_role or not type_proves):
                unjudged += 1
                continue
            if content_role and role != content_role:
                continue
            if ct_set and not type_proves and role not in ct_set:
                continue
        hits.append((el, conf))

    filters = []
    if content_role:
        filters.append(f"role: {content_role}")
    if content_types:
        filters.append(f"types: {', '.join(content_types)}")
    filter_desc = f" ({'; '.join(filters)})" if filters else ""
    notes = []
    if unreadable:
        notes.append(f"{unreadable} result(s) carried no readable element.")
    if unjudged:
        notes.append(
            f"{unjudged} result(s) carried a malformed contentMetadata, so "
            "whether they match the filter is UNKNOWN."
        )

    if not hits:
        if notes:
            return tool_error(
                f"Search result UNKNOWN for '{text}'{filter_desc}: none "
                f"proven to match. {' '.join(notes)}"
            )
        return [
            types.TextContent(
                type="text",
                text=f"No elements found matching: {text}{filter_desc}",
            )
        ]
    lines = [
        f"Found {len(hits)} element(s) matching '{text}'{filter_desc}:",
        "",
    ]
    for el, conf in hits:
        line = format_element_summary(el)
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            line += f" (confidence {conf:.2f})"
        lines.append(line)
    if notes:
        lines += ["", *notes]
    return [types.TextContent(type="text", text="\n".join(lines))]


async def _sdk_find(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    query = arguments["query"]
    context = arguments.get("context")
    confidence_threshold = arguments.get("confidence_threshold")
    response = await ui_client.sdk_ai_find(
        query,
        context=context,
        confidence_threshold=confidence_threshold,
    )
    if not response.success:
        return error_result(response)
    data = as_dict(response.data)
    # ui-bridge ai/find.ts FindResult: `found` and `ambiguous` are
    # booleans on every variant. An absent `found` is UNKNOWN, and so
    # is an absent `ambiguous` on a match, where it picks the answer.
    found = data.get("found")
    ambiguous = data.get("ambiguous")
    if not isinstance(found, bool) or (found and not isinstance(ambiguous, bool)):
        return tool_error(
            f"Find result UNKNOWN for '{query}': the response did not say "
            f"whether, or how unambiguously, it matched (got "
            f"found={found!r}, ambiguous={ambiguous!r}). This is not "
            "'not found'."
        )

    if not found:
        reason = data.get("reason", "No matching element found")
        partial = data.get("partialMatches", [])
        lines = [f"Not found: {reason}"]
        if partial:
            lines.append("")
            lines.append("Partial matches:")
            for p in partial[:3]:
                pid = p.get("elementId", "?")
                pconf = p.get("confidence", 0)
                pdiff = p.get("differentiator", "")
                lines.append(f"  - {pid} ({pconf:.0%}) {pdiff}")
        return [types.TextContent(type="text", text="\n".join(lines))]

    if ambiguous:
        suggestion = data.get("suggestion", "")
        candidates = data.get("candidates", [])
        lines = [f"Ambiguous match for '{query}':", ""]
        for c in candidates:
            cid = c.get("elementId", "?")
            cconf = c.get("confidence", 0)
            cdiff = c.get("differentiator", "")
            lines.append(f"  - {cid} ({cconf:.0%}) {cdiff}")
        if suggestion:
            lines.append("")
            lines.append(suggestion)
        return [types.TextContent(type="text", text="\n".join(lines))]

    # Successful unique match
    element_id = data.get("elementId", "?")
    confidence = data.get("confidence", 0)
    reasons = data.get("matchReasons", [])
    alternatives = data.get("alternatives", [])

    lines = [f"Found: {element_id} ({confidence:.0%})"]
    if reasons:
        lines.append(f"  Matched by: {', '.join(reasons[:5])}")

    # Show element details if available
    element = data.get("element", {})
    el_type = element.get("type", "")
    el_label = element.get("label", "") or element.get("description", "")
    if el_type or el_label:
        lines.append(f"  [{el_type}] {el_label}")

    if alternatives:
        lines.append(f"  +{len(alternatives)} alternative(s)")

    return [types.TextContent(type="text", text="\n".join(lines))]


async def _sdk_ai_execute(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    instruction = arguments["instruction"]
    response = await ui_client.sdk_ai_execute(instruction)
    if not response.success:
        return error_result(response, f"Action failed: '{instruction}'")
    return _nl_action_result(instruction, response.data)


async def _sdk_ai_assert(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    text = arguments["text"]
    assert_state = arguments.get("state", "exists")
    response = await ui_client.sdk_ai_assert(text, assert_state)
    if not response.success:
        return tool_error(
            f"Assertion could not be evaluated: {response.describe_error()}"
        )
    return _assertion_result(text, assert_state, response.data)


FAMILY = Family(
    "ai",
    tools=TOOLS,
    handlers={
        "sdk_ai_search": _sdk_ai_search,
        "sdk_find": _sdk_find,
        "sdk_ai_execute": _sdk_ai_execute,
        "sdk_ai_assert": _sdk_ai_assert,
    },
)
