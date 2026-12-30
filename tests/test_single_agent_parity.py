"""The google-adk single agent must share the multi-agent setup's model, tools and prompts."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("GRAPHRAG_MCP_URL", "http://localhost:1/mcp")
os.environ.setdefault("GRAPHRAG_AUTH_HEADER", "test")

from google.adk.agents.llm_agent import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.genai import types

from agenticeoecosystem.agents import multi_agent, single_agent

ROOT = Path(__file__).resolve().parents[1]

# Runs in its own process because other tests restrict which sub-agents get loaded.
PARITY_SCRIPT = """
import json
from agenticeoecosystem.agents import multi_agent as m, single_agent as s
specialists = [a for a in m.root.sub_agents if a.name != "vlm_agent"]
vision = next(a for a in m.root.sub_agents if a.name == "vlm_agent")
clone = s.root.sub_agents[0]
print("RESULT" + json.dumps({
    "specialists": len(specialists),
    "same_model": all(a.model is s.root.model for a in [m.root, *specialists]),
    "same_tools": [id(t) for a in specialists for t in a.tools] == [id(t) for t in s.root.tools[:-1]],
    "added_tool": s.root.tools[-1].name,  # ADK appends the vision tool itself.
    "guides_verbatim": all(a.instruction in s.root.instruction for a in specialists),
    "vision": [clone.model is vision.model, clone.instruction == vision.instruction,
               clone.tools == vision.tools, clone.mode, len(s.root.sub_agents)],
    "multi_intact": all(a.parent_agent is m.root for a in m.root.sub_agents),
    "head": s.root.instruction.split("TOOL GUIDES:")[0],
}))
"""


class ScriptedLlm(BaseLlm):
    """Replay fixed turns: a (tool, args) pair is a call, a string is a text answer."""

    turns: list
    seen: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.append(llm_request)
        turn = self.turns.pop(0)
        part = (types.Part(text=turn) if isinstance(turn, str) else
                types.Part(function_call=types.FunctionCall(name=turn[0], args=turn[1])))
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=10, candidates_token_count=1))


def load_images(path: str) -> dict:
    """Pretend to load an image."""
    return {"loaded": path}


def broken_tool() -> dict:
    """Fail like a dropped MCP connection."""
    raise ConnectionError("server closed")


def vision_agent(turns: list) -> Agent:
    return Agent(name="vlm_agent", description="Looks at images.", instruction="Look.",
                 model=ScriptedLlm(model="vlm", turns=turns), tools=[load_images])


class SingleAgentParityTests(unittest.TestCase):
    def run_root(self, root: Agent) -> dict:
        runner = Runner(agent=root, app_name=multi_agent.APP_NAME,
                        session_service=multi_agent.session_service)
        return json.loads(asyncio.run(multi_agent.get_ans_tool_path("Question", agent_runner=runner)))

    def test_real_roster_shares_everything_but_delegation(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        env.pop("AGENTICEO_SUBAGENTS", None)
        run = subprocess.run([sys.executable, "-W", "ignore", "-c", PARITY_SCRIPT], env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        result = json.loads(run.stdout.split("RESULT", 1)[1])
        self.assertEqual(result["specialists"], 10)
        for key in ("same_model", "same_tools", "guides_verbatim", "multi_intact"):
            self.assertTrue(result[key], key)
        self.assertEqual(result["added_tool"], "vlm_agent")
        self.assertEqual(result["vision"], [True, True, True, "single_turn", 1])
        for word in ("sub-agent", "delegat", "rout", "handoff"):
            self.assertNotIn(word, result["head"].lower())

    def test_errors_images_and_tokens_are_recorded(self) -> None:
        """Failures return to the model, and the vision step appears in the trace and token count."""
        specialist = Agent(name="gis_agent", model="unused", instruction="Guide.", tools=[broken_tool])
        model = ScriptedLlm(model="candidate", turns=[
            ("broken_tool", {}), ("invented_tool", {}),
            ("vlm_agent", {"request": "What does a.png show?"}), "A river."])
        with patch.object(single_agent, "build_instruction", return_value="Prompt"):
            root = single_agent.build_single_agent(
                [specialist, vision_agent([("load_images", {"path": "a.png"}), "I see a river."])],
                model, "unused")
        result = self.run_root(root)
        self.assertEqual(result["final_answer"], "A river.")
        self.assertEqual([call["function_name"] for call in result["tools_called"]],
                         ["broken_tool", "invented_tool", "load_images"])
        self.assertIn("server closed", result["tools_called"][0]["error"])
        self.assertIn("error", result["tools_called"][1])
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (60, 6))

    def test_multi_agent_recovers_from_the_same_tool_error(self) -> None:
        """Documents the ADK behaviour that the single agent's error handling mirrors."""
        specialist = Agent(name="gis_agent", mode="single_turn", instruction="Guide.", tools=[broken_tool],
                           model=ScriptedLlm(model="candidate", turns=[("broken_tool", {})]))
        root = Agent(name="orchestrator_agent", sub_agents=[specialist],
                     on_tool_error_callback=multi_agent._on_tool_error,
                     model=ScriptedLlm(model="candidate", turns=[
                         ("gis_agent", {"request": "Try"}), "The tool failed."]))
        self.assertEqual(self.run_root(root)["final_answer"], "The tool failed.")

    def test_changed_orchestrator_prompt_is_not_silently_accepted(self) -> None:
        with self.assertRaisesRegex(ValueError, "update _PROMPT_EDITS"):
            single_agent.build_instruction("A different prompt", [])

    def test_colliding_tool_names_are_rejected(self) -> None:
        agent = Agent(name="single_agent", model=ScriptedLlm(model="candidate", turns=[]),
                      tools=[load_images, load_images])
        with self.assertRaisesRegex(RuntimeError, "load_images"):
            asyncio.run(single_agent.require_unique_tool_names(agent))

    def test_failed_attempt_does_not_keep_an_old_answer(self) -> None:
        from agenticeoecosystem.evaluation.dataclasses import Solution, Task, TaskSet
        from agenticeoecosystem.evaluation.runners import pipeline_runner

        old = Task(task_text="Q", generated_solution=Solution(final_answer="old"),
                   generated_solution_input_tokens=5, candidate_artifacts=[{"sha256": "x"}])
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            with patch.object(pipeline_runner, "run_pipeline", side_effect=TimeoutError), \
                 patch.object(pipeline_runner, "_write_run_summary"), \
                 patch("agenticeoecosystem.utils.healthcheck.run_preflight_healthcheck",
                       AsyncMock(return_value={"MCP": True})):
                tasks, _, _ = pipeline_runner.generate_solutions(
                    TaskSet(tasks=[old]), model="test", temperature=0, pipeline="multi",
                    skip_solved=False)
        finally:
            loop.close()
            asyncio.set_event_loop(None)
        self.assertIsNone(tasks[0].generated_solution)
        self.assertIsNone(tasks[0].generated_solution_input_tokens)
        self.assertEqual(tasks[0].candidate_artifacts, [])
        self.assertIn("vlm_agent", tasks.metadata["sub_agents"])


if __name__ == "__main__":
    unittest.main()
