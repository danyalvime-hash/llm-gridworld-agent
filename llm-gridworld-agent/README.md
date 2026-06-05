# llm-gridworld-agent

I drop an LLM agent into a small 2D grid world where it can see its
surroundings, take actions, and try to reach a goal. The world is simple. The
part I actually cared about is the harness: the interface between an agent and
an environment it can act in.

> Task the agent has to solve: *find the key, pick it up, open the locked
> door, and reach the goal.*

The same harness runs two agents you can swap:

- a mock / rule-based agent that always solves the world, so you can run a
  complete, successful episode with no API key;
- an LLM agent backed by the Anthropic Claude API, which reads the world as
  text, reasons, and picks actions as JSON.

---

## Quick start

```bash
# 1. Create and activate a virtual environment.
python3 -m venv .venv && source .venv/bin/activate

# 2. Run the mock agent. No API key, no dependencies required.
python3 src/main.py --agent mock
```

That prints a full step-by-step trace and ends in `SUCCESS - goal reached`.
A captured copy lives in [`examples/successful_run.log`](examples/successful_run.log).

To run the Claude-backed agent:

```bash
pip install -r requirements.txt          # installs the anthropic SDK
cp .env.example .env                      # then edit .env and add your key
python3 src/main.py --agent llm
```

Run the tests. No API key needed, since the LLM agent's parsing, retry, and
fallback logic are exercised with a fake client:

```bash
python3 -m unittest discover -s tests -v
```

---

## What it looks like

```
--- Step 6 --------------------------------------------------
  Observation : pos=(1, 6) inv=[] door=closed
  Adjacent    : north=empty floor, south=wall (impassable), east=empty floor, west=wall (impassable)
  Thought     : I am standing on the key; pick it up.
  Action      : pick_up  [ok ]
  Result      : You pick up the key. It is now in your inventory.
  State       : pos=(1, 6) has_key=True door_open=False steps=6
  Map         :
                ########
                #......#
                #.####.#
                #.#G.#.#
                #.#..#.#
                #.##D#.#
                #@.....#
                ########
```

The world itself:

```
########       #  wall / obstacle    .  floor
#A.....#       A  agent start        K  key
#.####.#       D  locked door        G  goal / exit
#.#G.#.#
#.#..#.#       In-run rendering uses:
#.##D#.#         @ = you   / = open door
#K.....#
########
```

The goal `G` sits inside a walled room whose only entrance is the door `D`, and
the door will not open without the key `K`. So the layout forces the full
sequence. There is no shortcut to the goal.

> The captured trace in `examples/` is a mock-agent run. It is deterministic
> and needs no API key, so it reproduces byte-for-byte. The Claude agent runs
> through the same `Runner`, so an `--agent llm` run prints a trace in the
> identical format. Only the `Thought` lines differ, since those come from the
> model.

---

## Architecture

Each component maps to one of the roles the task calls for. Each lives in its
own module and does one job.

| Component | File | Responsibility |
|-----------|------|----------------|
| Environment | `src/environment.py` | Owns world state and the transition rules. The only thing that mutates state. |
| Observation | `src/models.py` | A structured snapshot of the agent's state and surroundings, with `to_dict()` (logging) and `to_prompt_text()` (LLM). |
| Action space | `src/models.py` | The `Action` enum plus parsing and validation. |
| Agent | `src/agent.py` | `MockAgent` (BFS planner) and `LLMAgent` (Claude). Both expose `decide(obs) -> Decision`. |
| Runner | `src/runner.py` | The `observe → decide → step → log` loop, with termination and tracing. |
| CLI | `src/main.py` | Argument parsing, `.env` loading, wiring it all together. |

Data flow each turn:

```
            ┌─────────────┐   Observation   ┌──────────┐
            │ Environment │ ───────────────▶ │  Agent   │
            │  (state +   │                  │ (reason) │
            │   rules)    │ ◀─────────────── │          │
            └─────────────┘     Action       └──────────┘
                   │  applies action, returns StepResult
                   ▼
              Runner logs the step, checks for done / timeout
```

The Runner never knows which agent it is driving, and neither agent can touch
world state directly. An agent can only propose an `Action` and receive an
`Observation`. That boundary is what makes it a harness.

---

## The observation format

Each turn the agent gets a single text block (see `Observation.to_prompt_text`)
with four kinds of information:

1. Self-state: position `(x, y)`, inventory, and whether the door is open.
2. Local adjacency: what sits immediately north/south/east/west (`wall`,
   `empty floor`, `door (closed, locked)`, `key`, `goal`, and so on). This
   drives the next move.
3. Visible objects: each landmark (key, door, goal) with its absolute
   coordinate, a compass bearing, and a Manhattan distance, so the agent can
   plan a route instead of wandering.
4. An ASCII map and legend: the full board, since the world is small and fully
   observable.

I made the world fully observable because the focus here is the harness, not
partial-observability exploration. Giving the agent adjacency, coordinates, and
a map together makes LLM runs reliable and easy to demonstrate. The structured
format also keeps the prompt unambiguous: explicit coordinate conventions, an
explicit list of legal actions, and feedback from the previous action are all
included so the model can correct itself. The same object serialises to JSON
(`to_dict`), so every step is machine-auditable in the logs.

---

## The action space

Seven actions, all fixed:

| Action | Effect |
|--------|--------|
| `move_north` / `move_south` / `move_east` / `move_west` | Move one cell. Blocked by walls, the map edge, or a closed door. |
| `pick_up` | Pick up the object on the current cell (used to take the key). |
| `open_door` | Open the locked door. Requires holding the key and standing adjacent to the door. |
| `look` | Do nothing this turn and re-observe. A safe no-op and fallback. |

The set is small and closed: a fixed enum that the model's output is validated
against, which makes parsing simple and keeps the agent honest. Movement is one
cardinal step at a time rather than "navigate to (x, y)", so planning stays the
agent's job, not the environment's. That is what exercises the reasoning loop.
`pick_up` and `open_door` are separate verbs rather than side effects of walking
into a cell, so the key→door→goal dependency shows up in the trace and has to be
reasoned about. `look` gives the LLM agent a fallback that is always valid,
which the harness also uses when it can't parse a response.

---

## How invalid actions are handled

There are two cases.

- Unparseable or unknown actions (LLM only): the model is asked again, up to
  `max_retries` (default 2), with its bad reply quoted back to it. If it still
  fails, the agent falls back to `look` so the run continues and the failure
  shows up in the trace instead of crashing.
- Illegal-but-known actions (walking into a wall, opening a door with no key,
  picking up nothing): the environment refuses them, leaves the world
  unchanged, and returns a `StepResult` with `valid=False` and a plain
  explanation. That message goes into the next observation, so the agent gets a
  chance to correct course. Invalid actions are counted and reported in the run
  summary.

---

## CLI options

```
python3 src/main.py [--agent mock|llm] [--max-steps N] [--model ID]
                    [--map PATH] [--log PATH] [--temperature T]
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--agent` | `mock` | `mock` (no key) or `llm` (Claude). |
| `--max-steps` | `40` | Step budget before the run is declared a failure. |
| `--model` | `$ANTHROPIC_MODEL` or `claude-sonnet-4-6` | Anthropic model id. |
| `--map` | built-in | Path to a custom ASCII map (see `examples/world_map.txt`). |
| `--log` | none | Also mirror the full trace to this file. |
| `--temperature` | `0.0` | Sampling temperature for the LLM agent. |

---

## Repository layout

```
llm-gridworld-agent/
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── models.py        # Tile/Action enums, Position, Observation, StepResult
│   ├── environment.py   # GridWorld: state + transition rules + rendering
│   ├── agent.py         # BaseAgent, MockAgent (BFS), LLMAgent (Claude)
│   ├── runner.py        # observe→decide→step→log loop
│   └── main.py          # CLI entry point + .env loader
├── tests/
│   └── test_harness.py  # env rules, mock-solves smoke test, LLM parse/retry/fallback
└── examples/
    ├── successful_run.log   # captured mock-agent episode
    └── world_map.txt        # the default map + legend
```

---

## Design choices & limitations

Choices

- Fully-observable world. Keeps the focus on the harness and makes LLM runs
  reproducible and easy to review.
- Single source of truth for state. Only the `Environment` mutates state;
  agents are pure `observe → act` functions. That makes the system easy to test
  and reason about.
- Mock agent ships first. Reviewers can verify a full success path in one
  command with zero setup, and it doubles as the oracle in the test suite.
- Constrained JSON I/O with tolerant parsing (handles code fences and stray
  prose), plus a retry-then-fallback policy.
- Standard library only for the core. The one third-party dependency
  (`anthropic`) is needed only for the LLM agent.

Limitations / what I'd do next with more time

- The mock agent gets a reference to the environment so it can plan over the
  true grid. It is an oracle for demonstration, not a learned policy.
- The world is fully observable. A natural extension is a vision radius so the
  agent has to explore, which turns the observation format into a real
  partial-observability problem.
- One hand-authored map and one task. The environment already loads arbitrary
  ASCII maps, so adding more worlds or tasks is straightforward.
- No memory beyond the previous action's result. A scratchpad or short history
  window would help the LLM on larger maps.

---

## Requirements

- Python 3.9+
- For the LLM agent only: `pip install -r requirements.txt` and an
  `ANTHROPIC_API_KEY`.
