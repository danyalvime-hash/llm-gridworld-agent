"""Command-line entry point for the grid-world agent harness.

Examples
--------
Run the deterministic mock agent (no API key needed)::

    python src/main.py --agent mock

Run the Claude-backed agent (requires ANTHROPIC_API_KEY)::

    python src/main.py --agent llm

Save the full trace to a file as well as stdout::

    python src/main.py --agent mock --log examples/successful_run.log
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

# Allow running both as `python src/main.py` and `python -m src.main`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import LLMAgent, MockAgent  # noqa: E402
from environment import DEFAULT_MAP, GridWorld  # noqa: E402
from runner import Runner  # noqa: E402


def load_dotenv(path: str = ".env") -> None:
    """Minimal ``.env`` loader so we avoid a hard dependency on python-dotenv.

    Lines of the form ``KEY=VALUE`` are loaded into ``os.environ`` unless the
    key is already set. Blank lines and ``#`` comments are ignored.
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def build_world(map_path: Optional[str]) -> GridWorld:
    if map_path:
        with open(map_path, "r", encoding="utf-8") as handle:
            return GridWorld.from_ascii(handle.read())
    return GridWorld.from_ascii(DEFAULT_MAP)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Place an LLM (or a mock) agent into a 2D grid world and "
        "watch it find a key, open a door, and reach the goal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--agent",
        choices=["mock", "llm"],
        default="mock",
        help="Which agent to run. 'mock' is deterministic and needs no API key.",
    )
    parser.add_argument("--max-steps", type=int, default=40, help="Step budget before failure.")
    parser.add_argument(
        "--model",
        default=None,
        help="Anthropic model id (defaults to $ANTHROPIC_MODEL or claude-sonnet-4-6).",
    )
    parser.add_argument("--map", default=None, help="Path to a custom ASCII map file.")
    parser.add_argument("--log", default=None, help="Also write the full trace to this file.")
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="Sampling temperature for the LLM agent."
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    load_dotenv()

    env = build_world(args.map)

    if args.agent == "mock":
        agent = MockAgent(env)
    else:
        try:
            agent = LLMAgent(model=args.model, temperature=args.temperature)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    # Tee output to a log file if requested.
    log_handle = open(args.log, "w", encoding="utf-8") if args.log else None
    try:
        out = _Tee(sys.stdout, log_handle) if log_handle else sys.stdout
        runner = Runner(env, agent, max_steps=args.max_steps, out=out)
        result = runner.run()
    finally:
        if log_handle:
            log_handle.close()

    return 0 if result.success else 1


class _Tee:
    """Write to several streams at once (used to mirror the trace to a file)."""

    def __init__(self, *streams) -> None:
        self.streams = [s for s in streams if s is not None]

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


if __name__ == "__main__":
    raise SystemExit(main())
