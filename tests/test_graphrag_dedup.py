"""Repeated GraphRAG replies are sent once; everything else reaches the model unchanged."""

import json
import os
import unittest

os.environ.setdefault("GRAPHRAG_MCP_URL", "http://localhost:1/mcp")
os.environ.setdefault("GRAPHRAG_AUTH_HEADER", "test")

from google.adk.models.llm_request import LlmRequest
from google.genai import types

from agenticeoecosystem.agents import multi_agent, single_agent
from agenticeoecosystem.agents.subagents.graphrag_dedup import (
    drop_repeated_graphrag_replies, repeats_text)


def reply(texts: list[str], structured: dict) -> dict:
    return {"content": [{"type": "text", "text": t} for t in texts],
            "structuredContent": structured, "isError": False}


class GraphragDedupTests(unittest.TestCase):
    def test_exact_repeats_are_recognised(self) -> None:
        for texts, structured in (
            (["plain é"], {"result": "plain é"}),
            (['{"a": [1, 2]}'], {"a": [1, 2]}),
            (['{"a": 1}'], {"result": {"a": 1}}),
            (['{"a": 1}', '{"a": 2}'], {"result": [{"a": 1}, {"a": 2}]}),
            (['{"a": 1}'], {"result": [{"a": 1}]}),
            (["x", "7"], {"result": ["x", "7"]}),
        ):
            self.assertTrue(repeats_text(reply(texts, structured)), structured)

    def test_extra_or_different_data_is_not_a_repeat(self) -> None:
        for texts, structured in (
            (["summary"], {"rows": [1, 2]}),
            (['{"a": 1}'], {"a": 1, "b": 2}),
            (['{"a": 1}'], {"a": True}),
            ([], {"result": "x"}),
        ):
            self.assertFalse(repeats_text(reply(texts, structured)), structured)

    def test_only_graphrag_replies_change_and_the_session_is_untouched(self) -> None:
        names = ["search_eoss", "query_ontology", "list_ontology_nodes", "search_moocs"]
        saved = [types.Content(role="user", parts=[
            types.Part.from_function_response(name=name, response=reply(["x"], {"result": "x"}))
            for name in names] + [types.Part(text="Question")])]
        before = saved[0].model_dump_json()
        request = LlmRequest(contents=list(saved))
        self.assertIsNone(drop_repeated_graphrag_replies(None, request))
        self.assertEqual(saved[0].model_dump_json(), before)
        parts = request.contents[0].parts
        self.assertEqual(["structuredContent" in p.function_response.response for p in parts[:4]],
                         [False, False, False, True])
        self.assertEqual(json.dumps(parts[0].function_response.response["content"]),
                         json.dumps([{"type": "text", "text": "x"}]))
        self.assertEqual(parts[4].text, "Question")

    def test_only_the_single_agent_uses_it(self) -> None:
        self.assertIs(single_agent.root.before_model_callback, drop_repeated_graphrag_replies)
        for agent in [multi_agent.root, *multi_agent.root.sub_agents]:
            self.assertIsNot(agent.before_model_callback, drop_repeated_graphrag_replies)


if __name__ == "__main__":
    unittest.main()
