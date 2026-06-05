"""Smoke + correctness tests for the grid-world harness.

Run with:  python -m unittest discover -s tests

Coverage:
  * the environment rules (invalid actions are rejected without mutating state);
  * the mock agent solves the default world end-to-end;
  * the LLM agent's response handling -- tolerant JSON parsing, the retry
    nudge, and the safe fallback -- exercised with a fake client so these run
    with no API key and no network.
"""

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import LLMAgent, MockAgent  # noqa: E402
from environment import DEFAULT_MAP, GridWorld  # noqa: E402
from models import Action  # noqa: E402
from runner import Runner  # noqa: E402

try:
    import anthropic  # noqa: F401  (only needed to construct LLMAgent)

    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False


class _Devnull:
    def write(self, *_):  # silence runner output during tests
        return 0

    def flush(self):
        pass


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.env = GridWorld.from_ascii(DEFAULT_MAP)

    def test_map_parses_required_elements(self):
        self.assertIsNotNone(self.env.key)
        self.assertIsNotNone(self.env.door)
        self.assertIsNotNone(self.env.goal)
        self.assertFalse(self.env.has_key)
        self.assertFalse(self.env.door_open)

    def test_walking_into_wall_is_invalid_and_noop(self):
        before = self.env.agent
        # Agent starts at top-left interior corner; north and west are walls.
        result = self.env.step(Action.MOVE_NORTH)
        self.assertFalse(result.valid)
        self.assertEqual(self.env.agent, before)

    def test_cannot_open_door_without_key(self):
        result = self.env.step(Action.OPEN_DOOR)
        self.assertFalse(result.valid)
        self.assertFalse(self.env.door_open)

    def test_cannot_pass_closed_door(self):
        # The door cell must be impassable until opened.
        self.assertFalse(self.env.is_passable(self.env.door))

    def test_observation_serialises(self):
        obs = self.env.observe()
        data = obs.to_dict()
        self.assertIn("position", data)
        self.assertIn("visible_objects", data)
        self.assertIsInstance(obs.to_prompt_text(), str)


class TestMockAgentSolves(unittest.TestCase):
    def test_mock_agent_completes_task(self):
        env = GridWorld.from_ascii(DEFAULT_MAP)
        agent = MockAgent(env)
        runner = Runner(env, agent, max_steps=60, out=_Devnull())
        result = runner.run()
        self.assertTrue(result.success, "mock agent should always reach the goal")
        self.assertEqual(result.invalid_actions, 0, "mock agent should make no illegal moves")
        # Sanity: the full required sequence actually happened.
        self.assertTrue(env.has_key)
        self.assertTrue(env.door_open)
        self.assertEqual(env.agent, env.goal)


class TestActionParsing(unittest.TestCase):
    def test_parses_canonical_and_messy_forms(self):
        self.assertEqual(Action.parse("move_north"), Action.MOVE_NORTH)
        self.assertEqual(Action.parse("  MOVE-NORTH "), Action.MOVE_NORTH)
        self.assertEqual(Action.parse("pick up"), Action.PICK_UP)

    def test_unknown_action_is_none(self):
        self.assertIsNone(Action.parse("teleport"))
        self.assertIsNone(Action.parse(""))
        self.assertIsNone(Action.parse(None))


class TestLLMResponseParsing(unittest.TestCase):
    """The tolerant parser must dig a valid action out of messy model output."""

    def test_plain_json(self):
        thought, action = LLMAgent._parse('{"thought": "go down", "action": "move_south"}')
        self.assertEqual(action, Action.MOVE_SOUTH)
        self.assertEqual(thought, "go down")

    def test_json_in_markdown_fence_with_prose(self):
        raw = 'Sure!\n```json\n{"thought": "grab it", "action": "pick_up"}\n```'
        thought, action = LLMAgent._parse(raw)
        self.assertEqual(action, Action.PICK_UP)
        self.assertEqual(thought, "grab it")

    def test_missing_thought_gets_placeholder(self):
        thought, action = LLMAgent._parse('{"action": "look"}')
        self.assertEqual(action, Action.LOOK)
        self.assertTrue(thought)  # non-empty placeholder

    def test_unknown_action_or_garbage_returns_none(self):
        self.assertIsNone(LLMAgent._parse('{"action": "fly"}'))
        self.assertIsNone(LLMAgent._parse("not json at all"))
        self.assertIsNone(LLMAgent._parse(""))


class _FakeClient:
    """Stands in for ``anthropic.Anthropic``; returns canned replies in order."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0
        self.messages = self  # the agent calls client.messages.create(...)

    def create(self, **_kwargs):
        self.calls += 1
        text = self._replies.pop(0)
        block = types.SimpleNamespace(type="text", text=text)
        return types.SimpleNamespace(content=[block])


@unittest.skipUnless(_HAS_ANTHROPIC, "anthropic SDK not installed")
class TestLLMRetryAndFallback(unittest.TestCase):
    """The LLM agent must recover from bad output instead of crashing."""

    def setUp(self):
        self.obs = GridWorld.from_ascii(DEFAULT_MAP).observe()

    def _agent(self, replies, max_retries=2):
        agent = LLMAgent(api_key="test-key", max_retries=max_retries)
        agent.client = _FakeClient(replies)
        return agent

    def test_good_reply_is_used_immediately(self):
        agent = self._agent(['{"thought": "x", "action": "move_south"}'])
        decision = agent.decide(self.obs)
        self.assertEqual(decision.action, Action.MOVE_SOUTH)
        self.assertEqual(agent.client.calls, 1)

    def test_retries_then_succeeds(self):
        agent = self._agent(["garbage", '{"thought": "ok", "action": "look"}'], max_retries=1)
        decision = agent.decide(self.obs)
        self.assertEqual(decision.action, Action.LOOK)
        self.assertEqual(agent.client.calls, 2)  # one bad, one good

    def test_falls_back_to_look_when_all_replies_fail(self):
        agent = self._agent(["nope", "still bad"], max_retries=1)
        decision = agent.decide(self.obs)
        self.assertEqual(decision.action, Action.LOOK)  # safe no-op, no crash
        self.assertEqual(agent.client.calls, 2)


if __name__ == "__main__":
    unittest.main()
