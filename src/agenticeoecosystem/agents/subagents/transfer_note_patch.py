"""
Optionally drops the paragraph that ADK adds to the coordinator's prompt when
an agent can be reached by hand-over.

WHY:
vlm_agent is reached through ADK's `transfer_to_agent`; the other specialists
are `single_turn` agents that ADK exposes as tools. For the hand-over ADK
appends "You have a list of other agents to transfer to: ..." which ends with
"the only available agents for `transfer_to_agent` function are `vlm_agent`".
Some models read this as "there are no other agents" and answer that they
cannot do the task, without calling any tool.

WHAT:
With MULTI_AGENT_DROP_TRANSFER_NOTE=1 the paragraph is left out of the prompt
of the top-level agent. The `transfer_to_agent` tool itself stays, and so does
the text that vlm_agent gets about handing back to the coordinator.

Off by default, so existing results stay reproducible.
"""

from __future__ import annotations

import logging
import os

from google.adk.flows.llm_flows import agent_transfer

logger = logging.getLogger(__name__)

_original_build = agent_transfer._build_transfer_instructions


def _enabled() -> bool:
    return os.getenv("MULTI_AGENT_DROP_TRANSFER_NOTE", "0") == "1"


def _build_transfer_instructions(tool_name, agent, target_agents) -> str:
    if _enabled() and agent.parent_agent is None:
        return ""
    return _original_build(tool_name, agent, target_agents)


def apply() -> None:
    """Install the switch. Safe to call multiple times."""
    agent_transfer._build_transfer_instructions = _build_transfer_instructions
    if _enabled():
        logger.info("transfer_note_patch: coordinator prompt without ADK's transfer paragraph")


def remove() -> None:
    """Restore ADK's own function."""
    agent_transfer._build_transfer_instructions = _original_build
