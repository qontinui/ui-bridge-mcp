"""The scenes family: a bounded read of the snapshot's ``scenes`` block.

A Scene Bridge app (``@qontinui/ui-bridge-scene``) adds a ``scenes`` key to its
snapshot: one ``SceneEntry`` per mounted scene (``sceneId``, ``provenance`` with
its ``frame``, and an ``entities`` list whose rows carry ``id``, ``elementId``,
``kind``, ``label`` and ``visibility``; ``packages/ui-bridge-scene/src/types.ts``
in ui-bridge). A scene can hold thousands of entities, so ``sdk_scenes`` caps
the rows it prints per scene and says how many it left out.

What the snapshot does NOT say is read as UNKNOWN, never as "no scenes":

- the runner labels its answer ``data.source``: ``sdk_app`` when the connected
  app answered, ``runner_ui`` when no app was connected and it answered from its
  own UI (which has no scenes). An absent label is an older runner, so the
  source is UNKNOWN;
- an absent ``scenes`` key means the answering app serves no Scene Bridge, or
  the source is not an app at all: what is mounted is UNKNOWN. Only an empty
  ``scenes`` array says no scene is mounted.

The full snapshot still crosses the runner; bounding it at the source belongs to
the scene adapter (plan 2026-12-05-ui-bridge-scene-adapter-for-webgl-worlds).
"""

from __future__ import annotations

from typing import Any

from mcp import types

from ..client import UIBridgeClient
from ..render import _shown
from ..results import (
    ToolResult,
    as_dict,
    count_or_unknown,
    error_result,
    text,
    tool_error,
)
from .family import Family

# Entity rows printed per scene unless the caller asks for another cap.
DEFAULT_MAX_ENTITIES = 50
# The most entity rows a caller may ask for per scene.
MAX_ENTITIES_LIMIT = 1000
# The most scenes one reply prints. A page mounts a handful; more is a fault the
# reply reports rather than prints.
MAX_SCENES = 20
# How much of an app-supplied id, kind or label one row shows.
FIELD_LIMIT = 80

SOURCE_APP = "sdk_app"
SOURCE_RUNNER_UI = "runner_ui"

TOOLS: tuple[types.Tool, ...] = (
    types.Tool(
        name="sdk_scenes",
        description="""List the 3D scenes the connected SDK app has mounted, bounded.

Reads the `scenes` block of the SDK snapshot (a Scene Bridge app,
@qontinui/ui-bridge-scene): per scene its id, frame, frozen flag, world tick and
freshness token, then one row per entity (id, elementId, kind, label,
visibility). At most `max_entities` rows per scene are printed (default 50), and
each scene says how many it returned of how many it holds (`returned/total`)
and the cap. At most 20 scenes are printed per reply; the reply says how many
more there were (filter with `scene_id`).

Filter with `scene_id` (one scene) and `kind` (entities of one kind). The scene
itself is the component `scene:<sceneId>` (see sdk_component_action); an
entity's elementId is its element (see sdk_element_action).

The reply names who answered (the runner's `data.source`): `sdk_app` is the
connected app, `runner_ui` means no SDK app is connected, and a runner that
sends no label is an UNKNOWN source. A snapshot with no `scenes` key is UNKNOWN,
never "no scenes"; only an empty list reads "no scenes mounted".""",
        inputSchema={
            "type": "object",
            "properties": {
                "scene_id": {
                    "type": "string",
                    "description": "Only this scene (its sceneId, not the scene:<id> component id)",
                },
                "kind": {
                    "type": "string",
                    "description": "Only entities of this kind",
                },
                "max_entities": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_ENTITIES_LIMIT,
                    "description": f"Most entity rows printed per scene (default {DEFAULT_MAX_ENTITIES})",
                },
            },
            "required": [],
        },
    ),
)


def _q(value: Any) -> str:
    """An app-supplied value as one bounded line: a string double-quoted and
    escaped so it cannot end its own quotes, anything else as JSON, and an
    absent value as ``unknown`` (never a defaulted empty string)."""
    if value is None:
        return "unknown"
    if not isinstance(value, str):
        return _shown(value, FIELD_LIMIT)
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{_shown(escaped, FIELD_LIMIT)}"'


def _source_phrase(source: Any) -> str:
    """Who answered the snapshot, as the runner labelled it."""
    if source is None:
        return (
            "source UNKNOWN (the runner sent no data.source; a runner that "
            "predates the label)"
        )
    if source == SOURCE_APP:
        return f"source {SOURCE_APP} (the connected SDK app)"
    return f"source {_q(source)}"


def _flag(value: Any) -> str:
    return str(value).lower() if isinstance(value, bool) else "unknown"


def _world_tick(provenance: dict[str, Any]) -> str:
    """The world tick, keeping the app's own reason when it sent none."""
    tick = provenance.get("worldTick")
    reason = provenance.get("worldClockReason")
    # Only an explicit null carries the app's reason; an absent key is unknown.
    if "worldTick" in provenance and tick is None and isinstance(reason, str):
        return f"null ({_q(reason)})"
    return count_or_unknown(tick)


def _read_cap(arguments: dict[str, Any]) -> int | str:
    """The per-scene cap, or why it is refused.

    The MCP protocol path validates against the listed schema first, so an
    in-process call through ``server.call_tool`` (which skips the schema) is
    what usually gets here with a bad cap. A refusal is an argument error, not
    a crash, so it is returned rather than raised into the dispatcher's
    catch-all.
    """
    cap: object = arguments.get("max_entities", DEFAULT_MAX_ENTITIES)
    # JSON Schema's `integer` admits an integral float (5.0), so the tool does.
    if isinstance(cap, float) and cap.is_integer():
        cap = int(cap)
    if isinstance(cap, bool) or not isinstance(cap, int):
        return f"max_entities must be an integer, got {type(cap).__name__}"
    if not 1 <= cap <= MAX_ENTITIES_LIMIT:
        return f"max_entities must be between 1 and {MAX_ENTITIES_LIMIT}, got {cap}"
    return cap


def _scene_header(scene: dict[str, Any]) -> str:
    provenance = scene.get("provenance")
    if not isinstance(provenance, dict):
        return f"Scene {_q(scene.get('sceneId'))}: provenance UNKNOWN (absent)"
    token = provenance.get("token")
    return (
        f"Scene {_q(scene.get('sceneId'))}: "
        f"frame {count_or_unknown(provenance.get('frame'))}, "
        f"frozen {_flag(provenance.get('frozen'))}, "
        f"worldTick {_world_tick(provenance)}, "
        f"token {_q(token) if isinstance(token, str) else 'unknown'}"
    )


def _entity_row(entity: dict[str, Any]) -> str:
    return (
        f"  - {_q(entity.get('id'))} element {_q(entity.get('elementId'))} "
        f"kind {_q(entity.get('kind'))} label {_q(entity.get('label'))} "
        f"visibility {_q(entity.get('visibility'))}"
    )


def _scene_lines(scene: dict[str, Any], kind: str | None, cap: int) -> list[str]:
    lines = [_scene_header(scene)]
    raw = scene.get("entities")
    if not isinstance(raw, list):
        lines.append("  entities: UNKNOWN (the scene carries no entities list)")
        return lines
    entities = [e for e in raw if isinstance(e, dict)]
    unreadable = len(raw) - len(entities)
    matching = (
        entities if kind is None else [e for e in entities if e.get("kind") == kind]
    )
    shown = matching[:cap]
    of_kind = (
        f" of kind {_q(kind)} ({len(entities)} of every kind)"
        if kind is not None
        else ""
    )
    lines.append(
        f"  entities: {len(shown)}/{len(matching)} returned{of_kind}, cap {cap}"
        + (f"; {unreadable} unreadable entries skipped" if unreadable else "")
    )
    lines.extend(_entity_row(entity) for entity in shown)
    if len(matching) > len(shown):
        lines.append(
            f"  … {len(matching) - len(shown)} more not shown "
            "(raise max_entities or filter by kind)"
        )
    return lines


async def _sdk_scenes(
    ui_client: UIBridgeClient, name: str, arguments: dict[str, Any]
) -> ToolResult:
    scene_id: str | None = arguments.get("scene_id")
    kind: str | None = arguments.get("kind")
    cap = _read_cap(arguments)
    if isinstance(cap, str):
        return tool_error(f"sdk_scenes: {cap}.")

    response = await ui_client.sdk_snapshot()
    if not response.success:
        return error_result(response)
    data = as_dict(response.data)
    source = data.get("source")

    if source == SOURCE_RUNNER_UI:
        return tool_error(
            "No SDK app connected: the runner answered the snapshot from its own "
            "UI (data.source: runner_ui), which mounts no scenes. What an app "
            "would mount is UNKNOWN until one connects (see sdk_status)."
        )
    if "scenes" not in data:
        return tool_error(
            f"Scenes UNKNOWN: the snapshot ({_source_phrase(source)}) carries no "
            "`scenes` key. The app may not mount a Scene Bridge, or may predate "
            "it; this is not a reading of 'no scenes'."
        )
    raw_scenes = data["scenes"]
    if not isinstance(raw_scenes, list):
        return tool_error(
            f"Scenes UNKNOWN: the snapshot ({_source_phrase(source)}) carries a "
            f"`scenes` value that is not a list ({type(raw_scenes).__name__})."
        )
    header = f"Scenes ({_source_phrase(source)})"
    if not raw_scenes:
        return text(f"{header}: no scenes mounted.")

    scenes = [s for s in raw_scenes if isinstance(s, dict)]
    if scene_id is not None:
        selected = [s for s in scenes if s.get("sceneId") == scene_id]
        if not selected:
            mounted = (
                ", ".join(_q(s.get("sceneId")) for s in scenes[:MAX_SCENES])
                or "none readable"
            )
            if len(scenes) > MAX_SCENES:
                mounted += f" (+{len(scenes) - MAX_SCENES} more)"
            skipped = len(raw_scenes) - len(scenes)
            if skipped:
                mounted += f"; {skipped} unreadable scene entries skipped"
            return tool_error(
                f"No mounted scene has sceneId {_q(scene_id)} "
                f"({_source_phrase(source)}; mounted: {mounted})."
            )
        scenes = selected

    lines = [f"{header}: {min(len(scenes), MAX_SCENES)}/{len(scenes)} scenes returned"]
    unreadable = sum(1 for s in raw_scenes if not isinstance(s, dict))
    if unreadable:
        lines[0] += f"; {unreadable} unreadable scene entries skipped"
    for scene in scenes[:MAX_SCENES]:
        lines.extend(_scene_lines(scene, kind, cap))
    if len(scenes) > MAX_SCENES:
        lines.append(
            f"… {len(scenes) - MAX_SCENES} more scenes not shown (filter by scene_id)"
        )
    return text("\n".join(lines))


FAMILY = Family(
    "scenes",
    tools=TOOLS,
    handlers={"sdk_scenes": _sdk_scenes},
)
