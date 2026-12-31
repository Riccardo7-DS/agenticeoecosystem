"""The full loop with a scripted model: real container, real MCP server, hidden scoring."""

import asyncio
import json
import os
import subprocess

import pytest

from tvc import sandbox
from tvc.agent import ARMS, Budget, Trace, library_docs, prompt, run_agent
from tvc.cli import one_run, report
from tvc.llm import ModelError
from tvc.sandbox import Sandbox, check
from tvc.tasks import TASKS
from tvc.toolserver import build

SETTINGS = {"model": "scripted", "temperature": 0, "design": "test"}


class Scripted:
    """Replays a list of (tool name, arguments) pairs, or plain text."""

    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    async def chat(self, messages, tools, seed):
        self.seen.append((json.loads(json.dumps(messages)), [t["function"]["name"] for t in tools]))
        s = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(s, Exception):
            raise s
        calls = [] if isinstance(s, str) else [{"id": f"call{len(self.seen):05d}", "name": s[0], "arguments": s[1] if isinstance(s[1], str) else json.dumps(s[1])}]
        return {"content": s if isinstance(s, str) else "", "tool_calls": calls, "finish_reason": "stop", "tokens_in": 10, "tokens_out": 5, "seconds": 0.0}


def submit(status="complete"):
    return ("submit_result", {"status": status, "summary": "done"})


OUT = "/work/output/result.tif"
NDWI_ARGS = {"green_path": "/work/input/B03.tif", "nir_path": "/work/input/B08.tif", "metadata_path": "/work/input/metadata.json", "output_path": OUT}
CODE = """
import rasterio, numpy as np
g = rasterio.open('/work/input/B03.tif'); n = rasterio.open('/work/input/B08.tif')
a = g.read(1).astype(float); b = n.read(1).astype(float); p = g.profile
a[a == 0] = np.nan; a = a - OFF; b = b - OFF
p.update(dtype='float32', nodata=np.nan)
rasterio.open('/work/output/result.tif', 'w', **p).write(((a - b) / (a + b)).astype('float32'), 1)
"""


def go(model, tmp_path, task="ndwi", arm="code"):
    return asyncio.run(one_run(model, tmp_path, task, arm, 0, Sandbox(tmp_path), SETTINGS))


def test_arms_differ_only_as_designed():
    p = {a: prompt(TASKS["ssm"], ARMS[a]) for a in ARMS}
    assert p["tool"].startswith(p["code"]) and p["library"].startswith(p["code"])
    assert p["code"].startswith(p["code_k0"]) and "specification" not in p["code_k0"]


def test_tool_and_library_arms_get_the_same_documentation(tmp_path):
    tools = asyncio.run(build(tmp_path).list_tools())
    assert [t.name for t in tools] == ["compute_ndwi", "temporal_mean_backscatter", "relative_soil_moisture"]
    squash = lambda s: " ".join(s.split())
    for t in tools:
        assert squash(t.description) in squash(library_docs())


def test_tool_server_refuses_paths_outside_the_run(tmp_path):
    s = build(tmp_path)
    for bad in ({"stack_path": "/etc/passwd", "output_path": OUT}, {"stack_path": "/work/../truth.npz", "output_path": OUT},
                {"stack_path": "/work/input/a.tif", "output_path": "/work/input/a.tif"}):
        with pytest.raises(Exception, match="outside|not allowed"):
            asyncio.run(s.call_tool("temporal_mean_backscatter", bad))


@pytest.mark.parametrize("options,rootless", [('["name=seccomp,profile=builtin","name=rootless"]', True), ('["name=seccomp,profile=builtin"]', False)])
def test_docker_user(options, rootless, monkeypatch):
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, options, ""))
    sandbox.docker_user.cache_clear()
    assert sandbox.docker_user() == ("0:0" if rootless else f"{os.getuid()}:{os.getgid()}")
    sandbox.docker_user.cache_clear()


@pytest.mark.docker
def test_isolation(tmp_path):
    check(Sandbox(tmp_path / "a"))
    check(Sandbox(tmp_path / "b", library=True))
    r = Sandbox(tmp_path / "a", timeout=3).run("while True: pass")
    assert r["exit_code"] is None and "longer" in r["stderr"]
    r = Sandbox(tmp_path / "a").run("import os; print(sorted(os.listdir('/work')))")
    assert r["stdout"].strip() == "['input', 'output']"


@pytest.mark.docker
@pytest.mark.parametrize("off,status,want", [(1000, "complete", "valid"), (0, "complete", "silent_error"), (0, "uncertain", "visible_error")])
def test_code_arm(off, status, want, tmp_path):
    r = go(Scripted(("run_python", {"code": CODE.replace("OFF", str(off))}), submit(status)), tmp_path)
    assert (r["label"], r["python_calls"], r["python_errors"], r["turns"]) == (want, 1, 0, 2), r


@pytest.mark.parametrize("task,fn,args", [
    ("ndwi", "compute_ndwi", NDWI_ARGS),
    ("s1_mean", "temporal_mean_backscatter", {"stack_path": "/work/input/s1_vv_stack.tif", "output_path": OUT}),
    ("ssm", "relative_soil_moisture", {"reference_stack_path": "/work/input/s1_vv_reference_stack.tif", "current_path": "/work/input/s1_vv_current.tif", "output_path": OUT}),
])
@pytest.mark.docker
def test_tool_and_library_arms(task, fn, args, tmp_path):
    m = Scripted((fn, args), submit())
    r = go(m, tmp_path, task, "tool")
    assert (r["label"], r["expert_calls"], r["expert_errors"]) == ("valid", 1, 0), r
    assert fn in m.seen[0][1]
    m = Scripted(("run_python", {"code": f"import eo_methods\nprint(eo_methods.{fn}(**{args!r}))"}), submit())
    r = go(m, tmp_path, task, "library")
    assert (r["label"], r["library_used"]) == ("valid", True), r
    assert fn not in m.seen[0][1]
    assert "| 1 | 1 | 0 |" in report(tmp_path)


def test_bad_behaviour_is_handled(tmp_path):
    m = Scripted("Here is the answer.", ("run_python", '{"code": "pri'), ("no_such_tool", {}), ("submit_result", {"status": "great"}), submit())
    r = go(m, tmp_path / "a")
    assert (r["label"], r["malformed_calls"], r["turns"]) == ("crash", 1, 5), r
    for messages, _ in m.seen:  # the history must stay valid for strict servers
        for x in messages:
            for c in x.get("tool_calls", []):
                json.loads(c["function"]["arguments"])
    assert go(Scripted("I am done."), tmp_path / "b")["ending"] == "stopped"


def test_budget_keeps_the_trace(tmp_path):
    (tmp_path / "input").mkdir()
    t = tmp_path / "t.jsonl"
    r = asyncio.run(run_agent(Scripted(("no_such_tool", {})), TASKS["ndwi"], ARMS["code"], Sandbox(tmp_path), Trace(t), 0, Budget(turns=4)))
    assert r["ending"] == "budget" and len(t.read_text().splitlines()) == 10


def test_endpoint_failure_is_not_scored_and_is_retried(tmp_path):
    assert go(Scripted(ModelError("HTTP 502")), tmp_path)["label"] == "infrastructure"
    r = go(Scripted(submit("failed")), tmp_path)
    assert (r["label"], r["attempt"]) == ("visible_error", "attempt2")
