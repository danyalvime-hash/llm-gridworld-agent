"""The episode loop: observe -> decide -> step -> log, until done or timeout.

The runner sequences the agent and the environment. It owns no world rules and
no agent logic; it just runs the loop and produces an auditable trace of what
happened.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List, Optional, TextIO

from agent import BaseAgent
from environment import GridWorld
from models import StepResult


@dataclass
class RunResult:
    """Summary of a completed episode."""

    success: bool
    steps: int
    max_steps: int
    invalid_actions: int
    history: List[dict] = field(default_factory=list)


class Runner:
    """Runs one agent against one environment and traces the interaction."""

    def __init__(
        self,
        env: GridWorld,
        agent: BaseAgent,
        max_steps: int = 40,
        out: Optional[TextIO] = None,
    ) -> None:
        self.env = env
        self.agent = agent
        self.max_steps = max_steps
        self.out = out if out is not None else sys.stdout

    def _emit(self, text: str = "") -> None:
        print(text, file=self.out)

    def run(self) -> RunResult:
        self.env.reset()
        self.agent.reset()

        history: List[dict] = []
        invalid = 0
        feedback: Optional[str] = None
        last_result: Optional[StepResult] = None
        success = False

        self._emit("=" * 64)
        self._emit(f"LLM GRID-WORLD AGENT  |  agent={self.agent.name}  max_steps={self.max_steps}")
        self._emit("=" * 64)
        self._emit(f"Goal: {self.env.GOAL_TEXT}")
        self._emit("Initial world:")
        self._emit(self._indent(self.env.render()))
        self._emit("")

        for step in range(1, self.max_steps + 1):
            observation = self.env.observe(last_action_result=feedback)
            observation.max_steps = self.max_steps

            decision = self.agent.decide(observation, feedback)
            result = self.env.step(decision.action)
            last_result = result
            feedback = result.message
            if not result.valid:
                invalid += 1

            self._trace(step, observation, decision, result)

            history.append(
                {
                    "step": step,
                    "observation": observation.to_dict(),
                    "thought": decision.thought,
                    "action": decision.action.value,
                    "result": result.to_dict(),
                    "state": self.env.state_summary(),
                }
            )

            if result.done:
                success = result.success
                break

        self._emit("=" * 64)
        if success:
            self._emit(f"SUCCESS - goal reached in {self.env.steps} steps "
                       f"({invalid} invalid action(s) along the way).")
        else:
            self._emit(f"FAILURE - goal not reached within {self.max_steps} steps "
                       f"({invalid} invalid action(s)).")
        self._emit("=" * 64)

        return RunResult(
            success=success,
            steps=self.env.steps,
            max_steps=self.max_steps,
            invalid_actions=invalid,
            history=history,
        )

    # -- tracing ----------------------------------------------------------

    def _trace(self, step: int, observation, decision, result: StepResult) -> None:
        """Print a clear, structured record of a single step."""
        status = "ok " if result.valid else "INVALID"
        self._emit(f"--- Step {step} " + "-" * 50)
        self._emit(f"  Observation : pos={observation.position} "
                   f"inv={observation.inventory or '[]'} "
                   f"door={'open' if observation.door_open else 'closed'}")
        adj = ", ".join(f"{d}={observation.adjacent[d]}" for d in ("north", "south", "east", "west"))
        self._emit(f"  Adjacent    : {adj}")
        self._emit(f"  Thought     : {decision.thought}")
        self._emit(f"  Action      : {decision.action.value}  [{status}]")
        self._emit(f"  Result      : {result.message}")
        self._emit(f"  State       : {self.env.state_summary()}")
        self._emit("  Map         :")
        self._emit(self._indent(self.env.render(), 16))
        self._emit("")

    @staticmethod
    def _indent(text: str, spaces: int = 4) -> str:
        pad = " " * spaces
        return "\n".join(pad + line for line in text.splitlines())
