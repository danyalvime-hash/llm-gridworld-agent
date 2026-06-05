"""Core data types shared across the harness.

Standard library only, no third-party imports. It defines:

* ``Tile``       - the static legend used by the ASCII map.
* ``Action``     - the agent's action space.
* ``Position``   - a simple (x, y) grid coordinate.
* ``Observation``- the structured snapshot handed to an agent each turn.
* ``StepResult`` - the environment's response to an action.

Coordinate convention
----------------------
The grid origin ``(0, 0)`` is the **top-left** cell. ``x`` increases to the
east (right) and ``y`` increases to the south (down). Therefore:

    north -> y - 1      south -> y + 1
    west  -> x - 1      east  -> x + 1

Keeping this in one place, and repeating it everywhere the agent can see it,
heads off the most common navigation bug.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class Tile(str, Enum):
    """Legend for the static ASCII map representation."""

    EMPTY = "."
    WALL = "#"
    KEY = "K"
    DOOR = "D"
    GOAL = "G"
    AGENT = "@"


class Action(str, Enum):
    """The complete action space available to the agent.

    Using ``str`` as a mixin means the members compare equal to their string
    value, serialise cleanly to JSON, and parse back without ceremony.
    """

    MOVE_NORTH = "move_north"
    MOVE_SOUTH = "move_south"
    MOVE_EAST = "move_east"
    MOVE_WEST = "move_west"
    LOOK = "look"
    PICK_UP = "pick_up"
    OPEN_DOOR = "open_door"

    @classmethod
    def values(cls) -> List[str]:
        return [a.value for a in cls]

    @classmethod
    def parse(cls, raw: str) -> Optional["Action"]:
        """Best-effort parse of a model-produced action string.

        Returns ``None`` when the string does not name a known action, so the
        caller can decide how to recover instead of raising.
        """
        if raw is None:
            return None
        key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
        for action in cls:
            if action.value == key:
                return action
        return None


# Mapping from a movement action to its (dx, dy) offset under the coordinate
# convention documented in the module docstring.
MOVE_DELTAS: Dict[Action, Tuple[int, int]] = {
    Action.MOVE_NORTH: (0, -1),
    Action.MOVE_SOUTH: (0, 1),
    Action.MOVE_EAST: (1, 0),
    Action.MOVE_WEST: (-1, 0),
}


@dataclass(frozen=True)
class Position:
    """An immutable (x, y) grid coordinate."""

    x: int
    y: int

    def translated(self, dx: int, dy: int) -> "Position":
        return Position(self.x + dx, self.y + dy)

    def manhattan(self, other: "Position") -> int:
        return abs(self.x - other.x) + abs(self.y - other.y)

    def as_tuple(self) -> Tuple[int, int]:
        return (self.x, self.y)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"({self.x}, {self.y})"


@dataclass
class VisibleObject:
    """A named object the agent can see, with where it is relative to the agent."""

    name: str
    position: Position
    direction: str          # e.g. "south", "north-east", or "here"
    distance: int           # Manhattan distance from the agent
    here: bool = False      # True when the agent stands on this object's cell

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "position": [self.position.x, self.position.y],
            "direction": self.direction,
            "distance": self.distance,
            "here": self.here,
        }


@dataclass
class Observation:
    """A structured snapshot of the world from the agent's point of view.

    The observation mixes three levels of information so the agent can reason
    globally and act locally:

    * ``position`` / ``inventory`` / ``door_open`` - the agent's own state.
    * ``adjacent`` - what sits immediately N/S/E/W (drives the next move).
    * ``visible_objects`` + ``ascii_map`` - the global layout, so the agent can
      plan a route rather than blunder around. The world is small and fully
      observable; the focus is the harness, not partial-observability
      exploration.
    """

    step: int
    max_steps: int
    position: Position
    inventory: List[str]
    door_open: bool
    goal: str
    adjacent: Dict[str, str]                  # direction -> description
    visible_objects: List[VisibleObject]
    ascii_map: str
    legend: Dict[str, str]
    last_action_result: Optional[str] = None  # feedback from the previous step

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> Dict:
        return {
            "step": self.step,
            "max_steps": self.max_steps,
            "position": [self.position.x, self.position.y],
            "inventory": list(self.inventory),
            "door_open": self.door_open,
            "goal": self.goal,
            "adjacent": dict(self.adjacent),
            "visible_objects": [o.to_dict() for o in self.visible_objects],
            "last_action_result": self.last_action_result,
        }

    def to_prompt_text(self) -> str:
        """Render the observation as a compact, human-readable block.

        This is exactly what the LLM agent sees, so I keep it unambiguous:
        explicit coordinates, an explicit list of legal actions, and a rendered
        map with a legend.
        """
        lines: List[str] = []
        lines.append(f"STEP {self.step} of {self.max_steps}")
        lines.append(f"GOAL: {self.goal}")
        lines.append("")
        lines.append(f"Your position: {self.position}")
        inv = ", ".join(self.inventory) if self.inventory else "(empty)"
        lines.append(f"Inventory: {inv}")
        lines.append(f"Door: {'OPEN' if self.door_open else 'CLOSED'}")
        lines.append("")
        lines.append("Immediately adjacent cells:")
        for direction in ("north", "south", "east", "west"):
            lines.append(f"  {direction:5s}: {self.adjacent.get(direction, 'unknown')}")
        lines.append("")
        lines.append("Objects you can see:")
        if self.visible_objects:
            for obj in self.visible_objects:
                where = "HERE (on this cell)" if obj.here else (
                    f"{obj.distance} step(s) to the {obj.direction}"
                )
                lines.append(f"  - {obj.name} at {obj.position}: {where}")
        else:
            lines.append("  (none)")
        lines.append("")
        lines.append("Map (top-left is (0,0); x increases east, y increases south):")
        lines.append(self.ascii_map)
        legend_str = "  ".join(f"{k}={v}" for k, v in self.legend.items())
        lines.append(f"Legend: {legend_str}")
        if self.last_action_result:
            lines.append("")
            lines.append(f"Result of your previous action: {self.last_action_result}")
        return "\n".join(lines)


@dataclass
class StepResult:
    """The environment's response to a single action."""

    action: Action
    valid: bool          # was the action legal in this state?
    message: str         # human-readable explanation of what happened
    done: bool = False   # has the episode terminated?
    success: bool = False  # did the agent achieve the goal?
    info: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "action": self.action.value,
            "valid": self.valid,
            "message": self.message,
            "done": self.done,
            "success": self.success,
        }
