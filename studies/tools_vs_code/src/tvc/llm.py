"""One OpenAI-compatible chat client for every model."""

import base64
import os
import time

from openai import APIConnectionError, APIStatusError, AsyncOpenAI


class ModelError(RuntimeError):
    """The endpoint failed. The run is repeated and never scored."""


class ChatModel:
    def __init__(self, model: str, temperature: float, max_tokens: int, timeout: float = 300):
        endpoint = os.environ.get("EVE_ENDPOINT")
        if not endpoint:
            raise ModelError("EVE_ENDPOINT is not set")
        user, pw = os.environ.get("EVE_USERNAME", ""), os.environ.get("EVE_PASSWORD", "")
        headers = {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()} if user else {}
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.client = AsyncOpenAI(base_url=endpoint, api_key="EMPTY", default_headers=headers, timeout=timeout, max_retries=2)

    async def chat(self, messages: list, tools: list, seed: int) -> dict:
        t = time.monotonic()
        try:
            r = await self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, tool_choice="auto", temperature=self.temperature,
                max_tokens=self.max_tokens, seed=seed)
        except APIStatusError as e:
            # The response body can echo the address, so only the status and type are kept.
            raise ModelError(f"HTTP {e.status_code} {type(e).__name__}") from None
        except APIConnectionError as e:
            raise ModelError(type(e).__name__) from None
        c = r.choices[0]
        return {
            "content": c.message.content or "",
            # Kept in the trace only. It is not sent back, so every model sees the same kind of history.
            "reasoning": getattr(c.message, "reasoning", None) or getattr(c.message, "reasoning_content", None) or "",
            "tool_calls": [{"id": k.id, "name": k.function.name, "arguments": k.function.arguments} for k in c.message.tool_calls or []],
            "finish_reason": c.finish_reason, "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
            "seconds": round(time.monotonic() - t, 2),
        }

    async def served_models(self) -> list[str]:
        try:
            return [m.id async for m in self.client.models.list()]
        except (APIStatusError, APIConnectionError) as e:
            raise ModelError(type(e).__name__) from None
