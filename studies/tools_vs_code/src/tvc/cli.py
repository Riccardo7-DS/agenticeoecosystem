"""Commands: check, run, report."""

import argparse
import asyncio
import hashlib
import json
import random
import subprocess
import tempfile
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .agent import ARMS, SYSTEM, Budget, Trace, prompt, run_agent, used_library
from .llm import ChatModel, ModelError
from .sandbox import Sandbox, SandboxError, check
from .scoring import LABELS, label, score_file
from .tasks import TASKS


def design_hash() -> str:
    """Changes when a prompt, tolerance, tool or the loop changes, so results are never mixed."""
    here = Path(__file__).parent
    h = hashlib.sha256()
    for f in ("agent.py", "tasks.py", "scoring.py", "sandbox.py", "toolserver.py", "library/eo_methods.py"):
        h.update((here / f).read_bytes())
    return h.hexdigest()[:12]


async def one_run(model, out: Path, task_id: str, arm_name: str, repeat: int, base: Sandbox, settings: dict) -> dict:
    """Instance `repeat` is the same scene in every arm, so arms are compared on equal inputs."""
    run = out / f"{task_id}__{arm_name}__{repeat}"
    done = run / "result.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["label"] != "infrastructure":
            return old
    # Each attempt gets its own folder; an attempt lost to infrastructure stays on disk.
    attempt = run / f"attempt{len(list(run.glob('attempt*'))) + 1}"
    work = attempt / "work"
    (work / "input").mkdir(parents=True)
    (work / "output").mkdir()
    task, arm = TASKS[task_id], ARMS[arm_name]
    truths = task.generate(work / "input", repeat)
    np.savez_compressed(attempt / "truth.npz", **truths)  # outside work, so never mounted
    sandbox = Sandbox(work, arm.library, base.backend, base.image, base.timeout, base.memory, base.cpus)
    res = {"task": task_id, "arm": arm_name, "repeat": repeat, "attempt": attempt.name, **settings}
    try:
        res |= await run_agent(model, task, arm, sandbox, Trace(attempt / "trace.jsonl"), seed=1000 * (repeat + 1))
        res["score"] = score_file(task_id, truths, work / "output" / "result.tif", arm.knowledge)
        res["label"] = label(res["ending"], res["status"], res["score"])
        if arm.library:
            res["library_used"] = used_library(attempt / "trace.jsonl")
    except (ModelError, SandboxError) as e:
        res |= {"label": "infrastructure", "error": f"{type(e).__name__}: {e}"}
    except Exception:
        res |= {"label": "infrastructure", "error": traceback.format_exc()[-1500:]}
    done.write_text(json.dumps(res, indent=2))
    return res


async def run_all(model, out, tasks, arms, repeats, sandbox, settings, parallel=1, on_result=lambda r: None):
    jobs = [(t, a, r) for t in tasks for a in arms for r in range(repeats)]
    random.Random(0).shuffle(jobs)  # spread server drift over the arms
    gate, streak = asyncio.Semaphore(parallel), 0

    async def go(job):
        nonlocal streak
        async with gate:
            if streak >= 3:  # endpoint or sandbox is down: stop instead of burning through the list
                return None
            r = await one_run(model, out, *job, sandbox, settings)
            streak = streak + 1 if r["label"] == "infrastructure" else 0
            on_result(r)
            return r

    return [r for r in await asyncio.gather(*map(go, jobs)) if r]


def report(out: Path) -> str:
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/result.json"))]
    cells = defaultdict(list)
    for r in rows:
        cells[r["task"], r["arm"]].append(r)
    cols = [*LABELS, "infrastructure"]
    lines = ["| task | arm | runs | " + " | ".join(cols) + " | expert code used | median turns | median tokens out | median seconds |",
             "|" + "---|" * (len(cols) + 7)]
    for t in TASKS:
        for a in ARMS:
            rs = cells.get((t, a))
            if not rs:
                continue
            n, ran = Counter(r["label"] for r in rs), [r for r in rs if "turns" in r]
            used = sum(bool(r.get("library_used") or r.get("expert_calls")) for r in ran) if a in ("tool", "library") else "-"
            med = lambda k: f"{np.median([r[k] for r in ran]):.0f}" if ran else "-"
            lines.append(f"| {t} | {a} | {len(rs)} | " + " | ".join(str(n[c]) for c in cols) + f" | {used} | {med('turns')} | {med('tokens_out')} | {med('seconds')} |")
    if len({(r["design"], r["model"], r["temperature"]) for r in rows}) > 1:
        lines.append("\nWARNING: these results mix different designs, models or temperatures.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(prog="tvc")
    p.add_argument("command", choices=["check", "run", "report", "prompts"])
    p.add_argument("--out", type=Path, default=Path("results/eve"))
    p.add_argument("--env", type=Path, help=".env file with EVE_ENDPOINT, EVE_USERNAME and EVE_PASSWORD")
    p.add_argument("--model", default="EVE-Instruct")
    p.add_argument("--temperature", type=float, default=0.15)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--backend", default="docker", choices=["docker", "apptainer"])
    p.add_argument("--image", default="tvc-sandbox:1", help="Docker tag, or path to a .sif file for Apptainer")
    a = p.parse_args()
    if a.command == "report":
        return print(report(a.out))
    if a.command == "prompts":
        for t in a.tasks:
            for n in a.arms:
                print(f"===== {t} / {n}\n{SYSTEM}\n-----\n{prompt(TASKS[t], ARMS[n])}\n")
        return
    if a.env:
        load_dotenv(a.env)
    with tempfile.TemporaryDirectory() as d:
        for lib in (False, True):
            print("sandbox", check(Sandbox(Path(d) / str(lib), lib, a.backend, a.image)))
    model = ChatModel(a.model, a.temperature, a.max_tokens)
    served = asyncio.run(model.served_models())
    print("served models", served)
    if a.model not in served:
        raise SystemExit(f"{a.model} is not served")
    if a.command == "check":
        return
    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    settings = {"model": a.model, "temperature": a.temperature, "max_tokens": a.max_tokens, "budget": asdict(Budget()),
                "design": design_hash(), "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", ".")),
                "backend": a.backend, "image": a.image}
    model = ChatModel(a.model, a.temperature, a.max_tokens)  # a client belongs to one event loop
    show = lambda r: print(r["task"], r["arm"], r["repeat"], r["label"], r.get("turns"), r.get("tokens_out"), r.get("seconds"), r.get("error", ""), flush=True)
    asyncio.run(run_all(model, a.out, a.tasks, a.arms, a.repeats, Sandbox(Path("."), backend=a.backend, image=a.image), settings, a.parallel, show))
    print(report(a.out))


if __name__ == "__main__":
    main()
