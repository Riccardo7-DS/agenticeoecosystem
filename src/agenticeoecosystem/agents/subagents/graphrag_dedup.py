"""Send each GraphRAG reply to the model once.

An MCP tool can return a reply twice: as text blocks in `content` and again as
`structuredContent`. google-adk's McpTool passes both on. For a GraphRAG search the
copy is about 27,000 tokens, so two searches overflow a 131,072-token context when
one agent holds everything.

`drop_repeated_graphrag_replies` is a google-adk before_model_callback. It edits only
the outgoing request, so saved traces keep the full reply, and only when the copy
repeats the text exactly. Only single_agent.py uses it: the published multi-agent runs
were made without it, and other tools' replies are still sent twice in both setups.
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest

GRAPHRAG_TOOLS = frozenset({"search_eoss", "query_ontology", "list_ontology_nodes"})


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def repeats_text(reply: dict[str, Any]) -> bool:
    """Return whether structuredContent holds exactly what the text blocks hold."""
    blocks = reply.get("content")
    structured = reply.get("structuredContent")
    if not isinstance(structured, dict) or not isinstance(blocks, list) or not blocks:
        return False
    if not all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in blocks):
        return False
    texts = [b["text"] for b in blocks]
    parsed = [_parse(text) for text in texts]
    # FastMCP wraps replies that are not objects as {"result": reply}, and sends a
    # list as one text block per item.
    candidates = [texts, parsed]
    if len(blocks) == 1:
        candidates += [texts[0], parsed[0]]
    wanted = [structured]
    if structured.keys() == {"result"}:
        wanted.append(structured["result"])
    # Compare as JSON, because Python treats True == 1 and 1 == 1.0.
    seen = {json.dumps(value, sort_keys=True) for value in candidates}
    return any(json.dumps(value, sort_keys=True) in seen for value in wanted)


def drop_repeated_graphrag_replies(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    """Remove the repeated half of GraphRAG replies from the outgoing request."""
    contents = []
    for content in llm_request.contents:
        parts = []
        for part in content.parts or []:
            result = part.function_response
            if result and result.name in GRAPHRAG_TOOLS and repeats_text(result.response or {}):
                # Copy, because these objects can be shared with the saved session.
                reply = {k: v for k, v in result.response.items() if k != "structuredContent"}
                part = part.model_copy(
                    update={"function_response": result.model_copy(update={"response": reply})})
            parts.append(part)
        contents.append(content.model_copy(update={"parts": parts}) if content.parts else content)
    llm_request.contents = contents
