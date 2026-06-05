"""The agents that drive the harness.

There are two of them:

* :class:`MockAgent`  - a deterministic, dependency-free planner that always
  solves the world. It is here so reviewers can run a complete, successful
  episode without an API key.
* :class:`LLMAgent`   - wraps the Anthropic Claude API. It turns the
  observation into a prompt, asks the model for a JSON action, validates the
  reply, and recovers when the output is malformed.

Both expose the same small interface::

    decision = agent.decide(observation, feedback)
    # -> Decision(action, thought, raw)

so the :class:`~runner.Runner` does not care which one it drives.
"""

from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from environment import GridWorld
from models import MOVE_DELTAS, Action, Observation, Position


@dataclass
class Decision:
    """An agent's chosen action plus the reasoning behind it."""

    action: Action
    thought: str
    raw: Optional[str] = None  # raw model output, for logging/debugging


class BaseAgent:
    """Interface every agent implements."""

    name = "base"

    def decide(self, observation: Observation, feedback: Optional[str] = None) -> Decision:
        raise NotImplementedError

    def reset(self) -> None:  # pragma: no cover - default no-op
        """Clear any per-episode internal state."""


# ---------------------------------------------------------------------------
# Mock / rule-based agent
# ---------------------------------------------------------------------------


class MockAgent(BaseAgent):
    """A deterministic oracle that always solves the default task.

    The mock agent gets a reference to the environment so it can plan over the
    true grid. Its job is to show the harness working end to end without an API
    key, not to model realistic partial-knowledge reasoning. It plans by
    sub-goal:

        1. If it does not hold the key -> path to the key, then ``pick_up``.
        2. Else if the door is closed   -> path beside the door, then ``open_door``.
        3. Else                          -> path to the goal.

    Paths are found with breadth-first search over passable cells, so the
    routes it takes are always shortest and always legal.
    """

    name = "mock"

    def __init__(self, env: GridWorld) -> None:
        self.env = env

    def decide(self, observation: Observation, feedback: Optional[str] = None) -> Decision:
        env = self.env

        # Sub-goal 1: get the key.
        if not env.has_key and env.key is not None:
            if env.agent == env.key:
                return Decision(Action.PICK_UP, "I am standing on the key; pick it up.")
            return self._step_towards({env.key}, env, "Head toward the key.")

        # Sub-goal 2: open the door.
        if not env.door_open:
            if env.agent.manhattan(env.door) == 1:
                return Decision(
                    Action.OPEN_DOOR, "I hold the key and stand beside the door; open it."
                )
            targets = self._passable_neighbours(env.door, env)
            return self._step_towards(targets, env, "Approach the door so I can open it.")

        # Sub-goal 3: reach the goal.
        if env.agent == env.goal:  # pragma: no cover - episode would already be done
            return Decision(Action.LOOK, "Already at the goal.")
        return self._step_towards({env.goal}, env, "Door is open; head to the goal.")

    # -- planning helpers -------------------------------------------------

    def _step_towards(self, targets: Set[Position], env: GridWorld, why: str) -> Decision:
        path = self._bfs(env.agent, targets, env)
        if not path or len(path) < 2:
            # No route found (should not happen on the default map); fail safe.
            return Decision(Action.LOOK, "No path available; look around.")
        nxt = path[1]
        dx, dy = nxt.x - env.agent.x, nxt.y - env.agent.y
        for action, delta in MOVE_DELTAS.items():
            if delta == (dx, dy):
                return Decision(action, why)
        return Decision(Action.LOOK, "Unexpected path step; look around.")

    @staticmethod
    def _passable_neighbours(pos: Position, env: GridWorld) -> Set[Position]:
        out: Set[Position] = set()
        for dx, dy in MOVE_DELTAS.values():
            n = pos.translated(dx, dy)
            if env.is_passable(n):
                out.add(n)
        return out

    @staticmethod
    def _bfs(start: Position, targets: Set[Position], env: GridWorld) -> Optional[List[Position]]:
        """Shortest path from ``start`` to the nearest cell in ``targets``.

        Treats the door as passable only if it is currently open (via
        ``env.is_passable``), which is exactly what we want: the planner will
        only route *through* the door once it has been opened.
        """
        if start in targets:
            return [start]
        frontier: deque = deque([start])
        came_from: Dict[Position, Optional[Position]] = {start: None}
        while frontier:
            current = frontier.popleft()
            for dx, dy in MOVE_DELTAS.values():
                nxt = current.translated(dx, dy)
                if nxt in came_from:
                    continue
                # Allow stepping onto a target even if it is special (e.g. key);
                # otherwise require the cell to be passable.
                if nxt not in targets and not env.is_passable(nxt):
                    continue
                came_from[nxt] = current
                if nxt in targets:
                    return MockAgent._reconstruct(came_from, nxt)
                frontier.append(nxt)
        return None

    @staticmethod
    def _reconstruct(came_from: Dict[Position, Optional[Position]], end: Position) -> List[Position]:
        path: List[Position] = [end]
        node: Optional[Position] = came_from[end]
        while node is not None:
            path.append(node)
            node = came_from[node]
        path.reverse()
        return path


# ---------------------------------------------------------------------------
# LLM agent (Anthropic Claude)
# ---------------------------------------------------------------------------


SYSTEM_PROMPT = """\
You are an agent acting inside a small 2D grid world. Each turn you receive a \
text observation describing your position, your inventory, the cells around \
you, the objects you can see, and an ASCII map. You must choose exactly ONE \
action to take.

Coordinate system: the top-left cell is (0, 0). x increases to the EAST \
(right); y increases to the SOUTH (down). Therefore:
  move_north -> y decreases   move_south -> y increases
  move_west  -> x decreases   move_east  -> x increases

The available actions are:
  move_north, move_south, move_east, move_west - move one cell. You cannot \
move into a wall (#), the edge of the map, or a closed door.
  pick_up    - pick up an object on your current cell (used to take the key).
  open_door  - open the locked door. You must be standing on a cell directly \
adjacent (N/S/E/W) to the door, AND you must already hold the key.
  look       - do nothing this turn and re-observe.

Strategy reminder: you must collect the key before the door will open, and you \
must open the door before you can pass through it to reach the goal (G).

You MUST respond with a single JSON object and nothing else, in exactly this \
form:
  {"thought": "<one short sentence of reasoning>", "action": "<one action>"}
The "action" value must be one of: move_north, move_south, move_east, \
move_west, look, pick_up, open_door.
"""


class LLMAgent(BaseAgent):
    """Drives the episode using the Anthropic Claude API."""

    name = "llm"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> None:
        try:
            import anthropic  # imported lazily so the mock agent needs no SDK
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "The 'anthropic' package is required for the LLM agent. "
                "Install it with `pip install anthropic`, or run with --agent mock."
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it (or put it in a .env "
                "file), or run with --agent mock to use the no-API demo."
            )

        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        self.client = anthropic.Anthropic(api_key=key)
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens

    def decide(self, observation: Observation, feedback: Optional[str] = None) -> Decision:
        user_text = observation.to_prompt_text()
        if feedback and not observation.last_action_result:
            user_text += f"\n\nResult of your previous action: {feedback}"

        last_raw = ""
        for attempt in range(self.max_retries + 1):
            user_message = user_text
            if attempt > 0:
                # Nudge the model after an unparseable / invalid response.
                user_message += (
                    "\n\nYour previous reply could not be used: "
                    f"{last_raw[:200]!r}. Respond with ONLY a JSON object of the "
                    'form {"thought": "...", "action": "<one valid action>"}.'
                )

            raw = self._call_model(user_message)
            last_raw = raw
            parsed = self._parse(raw)
            if parsed is not None:
                thought, action = parsed
                return Decision(action, thought, raw=raw)

        # Out of retries: fall back to a safe no-op so the loop keeps moving and
        # the failure is visible in the trace rather than crashing the run.
        return Decision(
            Action.LOOK,
            "Could not produce a valid action; looking around instead.",
            raw=last_raw,
        )

    # -- internals --------------------------------------------------------

    def _call_model(self, user_message: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
        return "".join(parts).strip()

    @staticmethod
    def _parse(raw: str):
        """Extract ``(thought, action)`` from a model reply, or ``None``.

        Tolerant of the model wrapping the JSON in prose or markdown fences: we
        locate the first balanced-looking ``{...}`` block and parse that.
        """
        if not raw:
            return None
        candidate = raw.strip()
        # Strip markdown code fences if present.
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            if candidate.lower().startswith("json"):
                candidate = candidate[4:]

        match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None

        action = Action.parse(data.get("action", ""))
        if action is None:
            return None
        thought = str(data.get("thought", "")).strip() or "(no reasoning given)"
        return thought, action
