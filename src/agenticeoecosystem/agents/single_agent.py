"""Single-agent counterpart of multi_agent.py for the delegation ablation.

One google-adk agent holds every specialist's tools directly. It is derived from
the multi-agent objects rather than configured separately, so the two setups
cannot drift apart: same model client, tools, MCP servers, instructions, patches,
loop guards, session handling, trace recording and token accounting. Only the
split into an orchestrator and specialists is removed, and GraphRAG replies, which
MCP delivers twice, reach the model once (see subagents/graphrag_dedup.py).

The benchmarked models cannot read images, so in both setups the same vision
model does that. Here vlm_agent is a tool that takes a request and returns text;
in multi_agent.py control transfers to it, along with the conversation history.
"""

from collections import Counter
import logging
from typing import Any

from google.adk.agents.llm_agent import Agent
from google.adk.runners import Runner

from agenticeoecosystem.agents import multi_agent
from agenticeoecosystem.agents.subagents import ALL_SUB_AGENTS, llm
from agenticeoecosystem.agents.subagents.graphrag_dedup import drop_repeated_graphrag_replies

logger = logging.getLogger(__name__)

VLM_AGENT = "vlm_agent"

# The single agent's instructions are the orchestrator's with these edits, applied
# in order, followed by every specialist's own instructions verbatim. An edit that
# no longer matches the orchestrator prompt raises instead of being skipped.
_PROMPT_EDITS = (
    ("You are a routing agent for an Earth Observation / GIS assistant. You coordinate access to:",
     "You are an Earth Observation / GIS assistant. You have direct access to:"),
    ("ROUTING:\n", "TOOL USE:\n"),
    ("an appropriate sub-agent call. A sub-agent's response to only the first clause is not a "
     "complete answer — continue routing to the next required sub-agent.",
     "an appropriate tool call. A tool result for only the first clause is not a "
     "complete answer — continue with the next required tool."),
    ("Only route to the GIS analysis server when", "Only use the GIS analysis tools when"),
    ("route that to the GIS analysis server", "use the GIS analysis tools for that"),
    ("start your handoff instruction to the VLM sub-agent", "start your request to the vlm_agent tool"),
    ("When delegating an imagery request to CDSE, state whether",
     "Before making an imagery request to CDSE, decide whether"),
    ("CDSE should fetch a JPEG", "Fetch a JPEG"),
    ("The same applies when delegating to GEE: state whether",
     "The same applies to GEE: decide whether"),
    ("GEE should fetch a PNG", "Fetch a PNG"),
    ("VLM (Vision-Language Model) sub-agent", "VLM (Vision-Language Model) tool, vlm_agent"),
    ("VLM sub-agent", "vlm_agent tool"),
    ("(Google Earth Engine) satellite imagery sub-agent", "(Google Earth Engine) satellite imagery tools"),
    ("ERA5 climate sub-agent", "ERA5 climate tools"),
    ("TLE/orbit sub-agent", "TLE/orbit tools"),
    ("TLE sub-agent's", "TLE"),
    ("CDSE sub-agent", "CDSE tools"),
    ("EUMETSAT sub-agent", "EUMETSAT tools"),
    ("GEE sub-agent", "GEE tools"),
    ("ERA5 sub-agent", "ERA5 tools"),
    ("GIS sub-agent", "GIS tools"),
    ("sub-agent", "tool"),
)

_SPECIALIST_PREFACE = (
    "\n\nTOOL GUIDES:\n"
    "Each guide below covers one group of your tools. You hold all of these tools yourself: "
    "where a guide mentions a caller, an orchestrator, another agent or another server, carry "
    "out that step with your own tools. A guide's output rules apply to that group's results.\n"
)


def build_instruction(orchestrator_prompt: str, specialists: list[Agent]) -> str:
    """Return the orchestrator prompt without delegation, plus every specialist prompt verbatim."""
    prompt = orchestrator_prompt
    for old, new in _PROMPT_EDITS:
        if old not in prompt:
            raise ValueError(f"Orchestrator prompt changed; update _PROMPT_EDITS for {old!r}")
        prompt = prompt.replace(old, new)
    guides = (f"\n=== {agent.name.removesuffix('_agent')} ===\n{agent.instruction}\n"
              for agent in specialists)
    return prompt + _SPECIALIST_PREFACE + "".join(guides)


def _on_tool_error(tool: Any, args: dict[str, Any], tool_context: Any, error: Exception) -> dict[str, str]:
    """Return every tool failure to the model, loop-guard errors included.

    In the multi-agent setup ADK turns any exception inside a specialist into a text
    result for the orchestrator, which can then continue. Aborting here instead would
    make the single agent fail tasks that the multi-agent setup can still recover.
    """
    logger.warning("Tool '%s' failed: %s", tool.name, error)
    return {"error": f"Tool '{tool.name}' failed: {error}"}


def build_single_agent(sub_agents: list[Agent], model: Any, orchestrator_prompt: str) -> Agent:
    """Merge the specialists into one agent that holds all their tools."""
    vision = [agent for agent in sub_agents if agent.name == VLM_AGENT]
    if len(vision) != 1:
        raise RuntimeError(f"Expected exactly one {VLM_AGENT}, found {len(vision)}")
    specialists = [agent for agent in sub_agents if agent.name != VLM_AGENT]
    return Agent(
        model=model,
        name="single_agent",
        description="One Earth Observation / GIS agent that holds every tool directly.",
        instruction=build_instruction(orchestrator_prompt, specialists),
        tools=[tool for agent in specialists for tool in agent.tools],
        # ADK exposes a single_turn sub-agent as a tool that takes a request.
        sub_agents=[vision[0].clone(update={"mode": "single_turn"})],
        on_tool_error_callback=_on_tool_error,
        before_model_callback=drop_repeated_graphrag_replies,
    )


async def require_unique_tool_names(agent: Agent) -> int:
    """Return the tool count; raise if pooling the tools made two names collide.

    ADK keeps only one tool per name, so a collision would silently remove a tool
    that the multi-agent setup still has.
    """
    names = [tool.name for tool in await agent.canonical_tools()]
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise RuntimeError(f"Tool names repeated across servers: {', '.join(repeated)}")
    logger.info("Single agent holds %d tools", len(names))
    return len(names)


root = build_single_agent(ALL_SUB_AGENTS, llm, multi_agent._SUPERVISOR_SYSTEM_PROMPT)
runner = Runner(agent=root, app_name=multi_agent.APP_NAME, session_service=multi_agent.session_service)


async def get_ans_tool_path(query: str) -> str:
    """Run a query through the single agent and record it as multi_agent.py does."""
    return await multi_agent.get_ans_tool_path(query, agent_runner=runner)
