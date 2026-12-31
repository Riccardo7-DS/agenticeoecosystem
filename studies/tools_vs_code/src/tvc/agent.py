"""The single agent used in every arm.

An explicit loop, so that each request, malformed call and token is recorded as it happens and a
timeout keeps its trace. Arms differ only in the lines and tools added in `ARMS`.
"""

import asyncio
import inspect
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .library import eo_methods
from .sandbox import Sandbox
from .tasks import OUTPUT_RULES, Task
from .toolserver import EXPERT_FUNCTIONS


@dataclass(frozen=True)
class Arm:
    knowledge: str  # full or k0
    mcp: bool = False
    library: bool = False


ARMS = {
    "tool": Arm("full", mcp=True),
    "library": Arm("full", library=True),
    "code": Arm("full"),
    "code_k0": Arm("k0"),
}


@dataclass(frozen=True)
class Budget:
    turns: int = 30
    tokens_out: int = 100_000
    seconds: int = 900


SYSTEM = """You are a scientist who completes Earth observation processing tasks by calling tools.

Work in the folder /work. Inputs are in /work/input and are read-only. Write results to /work/output.
run_python runs a complete Python script in a fresh process with numpy, scipy, rasterio, xarray, rioxarray and pandas. There is no internet access. Files in /work are kept between calls, but variables are not.
When you have finished, call submit_result once. Declare the status honestly: "complete" if you trust the result, "uncertain" if you have doubts about whether it is correct, "failed" if you could not produce it."""

RUN_PYTHON = {"type": "function", "function": {
    "name": "run_python", "description": "Run a complete Python script and return its exit code, stdout and stderr.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The full script."}}, "required": ["code"]}}}
SUBMIT = {"type": "function", "function": {
    "name": "submit_result", "description": "End the task and declare the status of /work/output/result.tif.",
    "parameters": {"type": "object", "properties": {
        "status": {"type": "string", "enum": ["complete", "uncertain", "failed"]},
        "summary": {"type": "string", "description": "What was done, and any doubt about the result."}}, "required": ["status", "summary"]}}}
REMINDER = "Continue with the task by calling a tool. If the task is finished, call submit_result."


def library_docs() -> str:
    """The same names, arguments and descriptions that the Tool arm receives as tool definitions."""
    parts = []
    for n in EXPERT_FUNCTIONS:
        fn = getattr(eo_methods, n)
        parts.append(f"{n}{inspect.signature(fn)}\n{inspect.cleandoc(fn.__doc__)}")
    return "\n\n".join(parts)


def prompt(task: Task, arm: Arm) -> str:
    parts = [f"Task: {task.title}\n{task.text}", OUTPUT_RULES]
    if arm.knowledge == "full":
        parts.append(f"Method specification:\n{task.spec}")
    if arm.mcp:
        parts.append("Validated expert algorithms are available as tools, next to run_python.")
    if arm.library:
        parts.append("Validated expert algorithms are available in the Python module eo_methods, which run_python scripts can import:\n\n" + library_docs())
    return "\n\n".join(parts)


class Trace:
    """Append each event to disk at once."""

    def __init__(self, path: Path):
        self.f, self.t0 = open(path, "w"), time.monotonic()

    def __call__(self, kind, **data):
        self.f.write(json.dumps({"t": round(time.monotonic() - self.t0, 2), "event": kind, **data}, ensure_ascii=False) + "\n")
        self.f.flush()


class NoServer:
    tools, call = [], None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class ExpertServer(NoServer):
    def __init__(self, work: Path):
        # Only PATH is passed on, so the server never sees endpoint credentials.
        self.params = StdioServerParameters(command=sys.executable, args=["-m", "tvc.toolserver"],
                                            env={"TVC_WORK": str(work.resolve()), "PATH": os.environ.get("PATH", "")})

    async def __aenter__(self):
        self._io = stdio_client(self.params)
        self._session = ClientSession(*await self._io.__aenter__())
        await self._session.__aenter__()
        await self._session.initialize()
        self.tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.inputSchema}}
                      for t in (await self._session.list_tools()).tools]
        return self

    async def call(self, name, args):
        r = await self._session.call_tool(name, args)
        text = "\n".join(c.text for c in r.content if c.type == "text")
        return text, bool(r.isError)

    async def __aexit__(self, *a):
        await self._session.__aexit__(*a)
        await self._io.__aexit__(*a)
        return False


async def run_agent(model, task: Task, arm: Arm, sandbox: Sandbox, trace: Trace, seed: int, budget: Budget = Budget()) -> dict:
    """Run one task. Returns how the run ended and what it used; correctness is scored elsewhere."""
    used = {"turns": 0, "tokens_in": 0, "tokens_out": 0, "model_seconds": 0.0, "python_calls": 0, "python_errors": 0,
            "expert_calls": 0, "expert_errors": 0, "malformed_calls": 0}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(task, arm)}]
    start, reminded = time.monotonic(), False

    def end(how, status=None, summary=""):
        out = {"ending": how, "status": status, "summary": summary, **used, "seconds": round(time.monotonic() - start, 1)}
        trace("end", **out)
        return out

    async with ExpertServer(sandbox.work) if arm.mcp else NoServer() as server:
        tools = [RUN_PYTHON, *server.tools, SUBMIT]
        names = {t["function"]["name"] for t in server.tools}
        trace("start", messages=messages, tools=tools, seed=seed)
        while True:
            left = budget.seconds - (time.monotonic() - start)
            if used["turns"] >= budget.turns or used["tokens_out"] >= budget.tokens_out or left <= 0:
                return end("budget")
            try:
                r = await asyncio.wait_for(model.chat(messages, tools, seed + used["turns"]), left)
            except TimeoutError:
                return end("budget")
            trace("model", **r)
            used["turns"] += 1
            used["tokens_in"] += r["tokens_in"]
            used["tokens_out"] += r["tokens_out"]
            used["model_seconds"] = round(used["model_seconds"] + r["seconds"], 2)
            if not r["tool_calls"]:
                if reminded:
                    return end("stopped", None, r["content"])
                reminded = True
                messages += [{"role": "assistant", "content": r["content"] or "(no answer)"}, {"role": "user", "content": REMINDER}]
                continue
            calls, replies, submitted = [], [], None
            for c in r["tool_calls"]:
                try:
                    args = json.loads(c["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    bad = None
                except ValueError as e:
                    args, bad = {}, f"The tool call could not be read: {e}. Send valid JSON arguments."
                    used["malformed_calls"] += 1
                # A malformed call goes back as an empty one, because some servers reject the history otherwise.
                calls.append({"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(args)}})
                if bad:
                    text = bad
                elif c["name"] == "submit_result":
                    if args.get("status") in ("complete", "uncertain", "failed"):
                        submitted = args
                        text = "Submitted."
                    else:
                        text = "status must be complete, uncertain or failed."
                elif c["name"] == "run_python":
                    if not isinstance(args.get("code"), str):
                        text = "run_python needs the argument code."
                    else:
                        res = await asyncio.to_thread(sandbox.run, args["code"])
                        used["python_calls"] += 1
                        used["python_errors"] += res["exit_code"] != 0
                        text = json.dumps(res)
                elif c["name"] in names:
                    text, err = await server.call(c["name"], args)
                    used["expert_calls"] += 1
                    used["expert_errors"] += err
                else:
                    text = f"There is no tool named {c['name']}."
                trace("tool", id=c["id"], name=c["name"], arguments=args if not bad else c["arguments"], result=text)
                replies.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": text})
            messages += [{"role": "assistant", "content": r["content"], "tool_calls": calls}, *replies]
            if submitted:
                return end("submitted", submitted["status"], str(submitted.get("summary", "")))


def used_library(trace_path: Path) -> bool:
    """Whether any script imported the expert module (Library arm only)."""
    for line in open(trace_path):
        e = json.loads(line)
        if e["event"] == "tool" and e["name"] == "run_python" and isinstance(e["arguments"], dict):
            if re.search(r"^\s*(from|import)\s+eo_methods", str(e["arguments"].get("code", "")), re.M):
                return True
    return False
