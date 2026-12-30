"""MULTI_AGENT_DROP_TRANSFER_NOTE removes ADK's transfer paragraph from the coordinator only."""
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents.llm_agent import Agent
from google.adk.flows.llm_flows import agent_transfer
from google.adk.models.llm_request import LlmRequest

# Loaded by path: importing the subagents package starts the tool servers' setup.
_PATH = Path(__file__).parents[1] / "src/agenticeoecosystem/agents/subagents/transfer_note_patch.py"
_spec = importlib.util.spec_from_file_location("transfer_note_patch", _PATH)
transfer_note_patch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(transfer_note_patch)

NOTE = "You have a list of other agents to transfer to"


@pytest.fixture
def agents():
    vision = Agent(name="vlm_agent", description="Looks at images")
    helper = Agent(name="gis_agent", description="GIS", mode="single_turn")
    root = Agent(name="orchestrator_agent", instruction="Route.", sub_agents=[vision, helper])
    transfer_note_patch.apply()
    yield root, vision
    transfer_note_patch.remove()


def _request(agent):
    request = LlmRequest()
    request.append_instructions(["Route."])

    async def run():
        context = SimpleNamespace(agent=agent)
        async for _ in agent_transfer.request_processor.run_async(context, request):
            pass

    asyncio.run(run())
    return request.config.system_instruction, list(request.tools_dict)


@pytest.fixture(autouse=True)
def _plain_tool_context(monkeypatch):
    monkeypatch.setattr(agent_transfer, "ToolContext", lambda context: None)


@pytest.mark.parametrize("value", [None, "0"])
def test_off_by_default(agents, monkeypatch, value):
    monkeypatch.delenv("MULTI_AGENT_DROP_TRANSFER_NOTE", raising=False)
    if value is not None:
        monkeypatch.setenv("MULTI_AGENT_DROP_TRANSFER_NOTE", value)
    text, tools = _request(agents[0])
    assert NOTE in text and "`vlm_agent`" in text
    assert tools == ["transfer_to_agent"]


def test_switch_drops_paragraph_and_keeps_tool(agents, monkeypatch):
    monkeypatch.setenv("MULTI_AGENT_DROP_TRANSFER_NOTE", "1")
    text, tools = _request(agents[0])
    assert text.strip() == "Route."
    assert tools == ["transfer_to_agent"]


def test_vision_agent_text_is_unchanged(agents, monkeypatch):
    monkeypatch.setenv("MULTI_AGENT_DROP_TRANSFER_NOTE", "1")
    text, tools = _request(agents[1])
    assert NOTE in text and "orchestrator_agent" in text
    assert tools == ["transfer_to_agent"]
