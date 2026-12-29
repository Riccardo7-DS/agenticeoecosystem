"""Replies to several calls of the same tool must be recorded with the call they answer."""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from google.genai import types

os.environ.setdefault("GRAPHRAG_MCP_URL", "http://localhost:1/mcp")
os.environ.setdefault("GRAPHRAG_AUTH_HEADER", "test")

from agenticeoecosystem.agents import multi_agent  # noqa: E402

IDS = ("2104.04059", "2007.06501", "2106.13750")


def _event(*parts):
    return SimpleNamespace(author="arxiv_agent", usage_metadata=None, actions=None, error_message=None,
                           content=types.Content(role="model", parts=list(parts)), is_final_response=lambda: False)


def _call(paper, call_id):
    return types.Part(function_call=types.FunctionCall(id=call_id, name="get_abstract", args={"paper_id": paper}))


def _reply(paper, call_id):
    return types.Part(function_response=types.FunctionResponse(id=call_id, name="get_abstract", response={"paper_id": paper}))


class _Runner:
    def __init__(self, events):
        self.events = events

    async def run_async(self, **_):
        for event in self.events:
            yield event


@pytest.mark.parametrize("with_ids, reply_order", [(True, (0, 1, 2)), (True, (2, 0, 1)), (False, (0, 1, 2))])
def test_parallel_calls_keep_their_own_reply(monkeypatch, with_ids, reply_order):
    ids = [f"adk-{i}" if with_ids else None for i in range(3)]
    events = [_event(*(_call(p, c) for p, c in zip(IDS, ids))),
              _event(*(_reply(IDS[i], ids[i]) for i in reply_order))]
    monkeypatch.setattr(multi_agent, "runner", _Runner(events))
    recorded = json.loads(asyncio.run(multi_agent.get_ans_tool_path("task")))["tools_called"]
    assert [(s["arguments"]["paper_id"], s["tool_result"]["paper_id"]) for s in recorded] == [(p, p) for p in IDS]
    assert all(set(s) == {"function_name", "arguments", "tool_result"} for s in recorded)
