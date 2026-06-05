"""The grid-world environment: world state + the rules for changing it.

The environment is the only component that mutates world state. Agents never
touch it directly; they receive an :class:`~models.Observation` and return an
:class:`~models.Action`, and the environment decides what that action means.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from models import (
    MOVE_DELTAS,
    Action,
    Observation,
    Position,
    StepResult,
    Tile,
    VisibleObject,
)


# The default world. Parsed character-by-character (see ``from_ascii``).
#
#   #  wall            .  empty floor
#   A  agent start     K  key
#   D  door (locked)   G  goal / exit
#
# The goal G sits inside a walled room whose only entrance is the door D, and
# the door cannot be opened without first collecting the key K. So the task
# needs the full sequence: key -> door -> goal.
DEFAULT_MAP = """\
########
#A.....#
#.####.#
#.#G.#.#
#.#..#.#
#.##D#.#
#K.....#
########"""


# Human-readable direction names for the four cardinal moves, keyed by delta.
_DIR_NAME = {
    (0, -1): "north",
    (0, 1): "south",
    (1, 0): "east",
    (-1, 0): "west",
}


def _relative_direction(frm: Position, to: Position) -> str:
    """A coarse compass bearing from ``frm`` to ``to`` (e.g. "south-east")."""
    dx = to.x - frm.x
    dy = to.y - frm.y
    vertical = "north" if dy < 0 else "south" if dy > 0 else ""
    horizontal = "west" if dx < 0 else "east" if dx > 0 else ""
    if vertical and horizontal:
        return f"{vertical}-{horizontal}"
    return vertical or horizontal or "here"


class GridWorld:
    """A small, fully-deterministic 2D grid world.

    State that changes during an episode:
      * ``agent`` - the agent's position.
      * ``has_key`` - whether the key has been collected.
      * ``door_open`` - whether the door has been opened.
      * ``steps`` - actions taken so far.
    """

    GOAL_TEXT = (
        "Find the key, pick it up, open the locked door, and reach the goal (G)."
    )

    def __init__(
        self,
        width: int,
        height: int,
        walls: Set[Position],
        agent_start: Position,
        key: Optional[Position],
        door: Position,
        goal: Position,
    ) -> None:
        self.width = width
        self.height = height
        self.walls = walls
        self.agent_start = agent_start
        self.goal = goal
        self.door = door
        self.key_start = key

        # Mutable episode state (initialised by reset()).
        self.agent: Position = agent_start
        self.key: Optional[Position] = key
        self.has_key: bool = False
        self.door_open: bool = False
        self.steps: int = 0
        self.reset()

    # -- construction -----------------------------------------------------

    @classmethod
    def from_ascii(cls, text: str) -> "GridWorld":
        """Build a world from an ASCII map (see ``DEFAULT_MAP`` for the legend).

        Only the leading block of lines is treated as the map: parsing stops at
        the first blank line, so a map file may carry a legend or notes below a
        blank separator (as ``examples/world_map.txt`` does).
        """
        rows: List[str] = []
        for line in text.splitlines():
            if line.strip() == "":
                break  # blank line ends the map; ignore any trailing notes
            rows.append(line)
        if not rows:
            raise ValueError("Map is empty.")
        height = len(rows)
        width = max(len(r) for r in rows)

        walls: Set[Position] = set()
        agent_start: Optional[Position] = None
        key: Optional[Position] = None
        door: Optional[Position] = None
        goal: Optional[Position] = None

        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                pos = Position(x, y)
                if ch == "#":
                    walls.add(pos)
                elif ch == "A":
                    agent_start = pos
                elif ch == "K":
                    key = pos
                elif ch == "D":
                    door = pos
                elif ch == "G":
                    goal = pos
                elif ch in (".", " "):
                    pass
                else:
                    raise ValueError(f"Unknown map character {ch!r} at {pos}")

        missing = [
            name
            for name, val in (
                ("agent start (A)", agent_start),
                ("door (D)", door),
                ("goal (G)", goal),
            )
            if val is None
        ]
        if missing:
            raise ValueError("Map is missing required element(s): " + ", ".join(missing))

        return cls(width, height, walls, agent_start, key, door, goal)  # type: ignore[arg-type]

    # -- episode lifecycle ------------------------------------------------

    def reset(self) -> None:
        """Restore the world to its initial configuration."""
        self.agent = self.agent_start
        self.key = self.key_start
        self.has_key = False
        self.door_open = False
        self.steps = 0

    @property
    def done(self) -> bool:
        return self.agent == self.goal

    # -- queries ----------------------------------------------------------

    def in_bounds(self, pos: Position) -> bool:
        return 0 <= pos.x < self.width and 0 <= pos.y < self.height

    def is_wall(self, pos: Position) -> bool:
        return pos in self.walls

    def is_passable(self, pos: Position) -> bool:
        """Can the agent stand on ``pos`` right now?

        Walls and out-of-bounds cells are never passable. The door cell is
        passable only once it has been opened.
        """
        if not self.in_bounds(pos) or self.is_wall(pos):
            return False
        if pos == self.door and not self.door_open:
            return False
        return True

    def _describe_cell(self, pos: Position) -> str:
        """A short description of what occupies ``pos`` (used for adjacency)."""
        if not self.in_bounds(pos):
            return "edge of the world (impassable)"
        if self.is_wall(pos):
            return "wall (impassable)"
        if pos == self.door:
            return "door (open, you can pass)" if self.door_open else "door (closed, locked)"
        if self.key is not None and pos == self.key:
            return "key (pick it up)"
        if pos == self.goal:
            return "goal"
        return "empty floor"

    # -- the core transition function ------------------------------------

    def step(self, action: Action) -> StepResult:
        """Apply ``action`` and return a :class:`StepResult`.

        Invalid actions (walking into a wall, opening a door without the key,
        etc.) do **not** raise and do **not** change the world; they return a
        result with ``valid=False`` and an explanatory message. Counting them
        as steps gives the agent honest feedback that its move was wasted.
        """
        self.steps += 1

        if action in MOVE_DELTAS:
            return self._move(action)
        if action == Action.LOOK:
            return StepResult(action, True, "You look around and take in your surroundings.")
        if action == Action.PICK_UP:
            return self._pick_up(action)
        if action == Action.OPEN_DOOR:
            return self._open_door(action)

        return StepResult(action, False, f"Unknown action: {action!r}.")

    def _move(self, action: Action) -> StepResult:
        dx, dy = MOVE_DELTAS[action]
        target = self.agent.translated(dx, dy)
        direction = _DIR_NAME[(dx, dy)]

        if not self.in_bounds(target):
            return StepResult(action, False, f"You cannot move {direction}: edge of the world.")
        if self.is_wall(target):
            return StepResult(action, False, f"You cannot move {direction}: a wall blocks you.")
        if target == self.door and not self.door_open:
            return StepResult(
                action, False, f"You cannot move {direction}: the door is closed and locked."
            )

        self.agent = target
        if self.done:
            return StepResult(
                action,
                True,
                f"You move {direction} and step onto the GOAL. Task complete!",
                done=True,
                success=True,
            )
        return StepResult(action, True, f"You move {direction} to {self.agent}.")

    def _pick_up(self, action: Action) -> StepResult:
        if self.key is not None and self.agent == self.key:
            self.key = None
            self.has_key = True
            return StepResult(action, True, "You pick up the key. It is now in your inventory.")
        if self.has_key:
            return StepResult(action, False, "You already hold the key; nothing here to pick up.")
        return StepResult(action, False, "There is nothing to pick up on this cell.")

    def _open_door(self, action: Action) -> StepResult:
        if self.door_open:
            return StepResult(action, False, "The door is already open.")
        adjacent = self.agent.manhattan(self.door) == 1
        if not adjacent:
            return StepResult(
                action, False, "You must be standing next to the door to open it."
            )
        if not self.has_key:
            return StepResult(action, False, "The door is locked. You need the key to open it.")
        self.door_open = True
        return StepResult(action, True, "You unlock and open the door with the key.")

    # -- observation ------------------------------------------------------

    def observe(self, last_action_result: Optional[str] = None) -> Observation:
        """Produce the structured observation handed to the agent this turn."""
        adjacent: Dict[str, str] = {}
        for (dx, dy), name in _DIR_NAME.items():
            adjacent[name] = self._describe_cell(self.agent.translated(dx, dy))

        visible = self._visible_objects()
        inventory = ["key"] if self.has_key else []

        return Observation(
            step=self.steps + 1,  # the step about to be taken
            max_steps=0,          # filled in by the runner
            position=self.agent,
            inventory=inventory,
            door_open=self.door_open,
            goal=self.GOAL_TEXT,
            adjacent=adjacent,
            visible_objects=visible,
            ascii_map=self.render(),
            legend={
                "@": "you",
                "#": "wall",
                "K": "key",
                "D": "closed door",
                "/": "open door",
                "G": "goal",
                ".": "floor",
            },
            last_action_result=last_action_result,
        )

    def _visible_objects(self) -> List[VisibleObject]:
        """List the notable objects in the world relative to the agent.

        The world is fully observable, so "visible" here means "every landmark
        that still matters": the key (if not yet collected), the door, and the
        goal. Each is annotated with a bearing and distance so the agent can
        plan without re-deriving geometry from the map.
        """
        objects: List[VisibleObject] = []

        def add(name: str, pos: Position) -> None:
            here = pos == self.agent
            objects.append(
                VisibleObject(
                    name=name,
                    position=pos,
                    direction="here" if here else _relative_direction(self.agent, pos),
                    distance=self.agent.manhattan(pos),
                    here=here,
                )
            )

        if self.key is not None:
            add("key", self.key)
        door_name = "open door" if self.door_open else "locked door"
        add(door_name, self.door)
        add("goal", self.goal)
        return objects

    # -- rendering --------------------------------------------------------

    def render(self) -> str:
        """Render the current world state as an ASCII map string."""
        grid: List[List[str]] = []
        for y in range(self.height):
            row: List[str] = []
            for x in range(self.width):
                pos = Position(x, y)
                if pos == self.agent:
                    row.append(Tile.AGENT.value)        # '@'
                elif pos in self.walls:
                    row.append(Tile.WALL.value)         # '#'
                elif pos == self.door:
                    row.append("/" if self.door_open else Tile.DOOR.value)
                elif self.key is not None and pos == self.key:
                    row.append(Tile.KEY.value)          # 'K'
                elif pos == self.goal:
                    row.append(Tile.GOAL.value)         # 'G'
                else:
                    row.append(Tile.EMPTY.value)        # '.'
            grid.append("".join(row))
        return "\n".join(grid)

    def state_summary(self) -> str:
        """One-line summary of mutable state, handy for logs."""
        return (
            f"pos={self.agent} has_key={self.has_key} "
            f"door_open={self.door_open} steps={self.steps}"
        )
