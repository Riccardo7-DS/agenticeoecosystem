"""Run agent code in a fresh container per call: no network, no secrets, read-only inputs.

Only the run's work folder is mounted, plus the expert library in the Library arm. Files in
/work persist between calls; Python variables do not.
"""

import functools
import json
import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

LIBRARY_DIR = Path(__file__).parent / "library"
OUTPUT_LIMIT = 8000


class SandboxError(RuntimeError):
    """The sandbox itself failed, as opposed to the agent's code."""


@functools.cache
def docker_user() -> str:
    """The container user that owns files as the caller does on the host.

    Rootless Docker maps user 0 to the caller's own account, and any other number to an
    unrelated one that cannot write to the run folder.
    """
    p = subprocess.run(["docker", "info", "--format", "{{json .SecurityOptions}}"], capture_output=True, text=True)
    if p.returncode != 0:
        raise SandboxError(p.stderr[-2000:])
    return "0:0" if "rootless" in p.stdout else f"{os.getuid()}:{os.getgid()}"


def _clip(text):
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return f"{text[:half]}\n... {len(text) - OUTPUT_LIMIT} characters cut ...\n{text[-half:]}"


@dataclass
class Sandbox:
    work: Path
    library: bool = False
    backend: str = "docker"
    image: str = "tvc-sandbox:1"
    timeout: int = 120
    memory: str = "4g"
    cpus: str = "2"

    def _command(self, name):
        work = self.work.resolve()
        lib = LIBRARY_DIR.resolve() / "eo_methods.py"
        if self.backend == "docker":
            cmd = ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--read-only", "--tmpfs", "/tmp:size=1g",
                   "--memory", self.memory, "--memory-swap", self.memory, "--cpus", self.cpus, "--pids-limit", "256",
                   "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", docker_user(),
                   "-v", f"{work}:/work", "-v", f"{work / 'input'}:/work/input:ro"]
            if self.library:
                cmd += ["-v", f"{lib}:/opt/eo/eo_methods.py:ro", "-e", "PYTHONPATH=/opt/eo"]
            return cmd + [self.image, "python", "-"]
        if self.backend == "apptainer":
            cmd = ["apptainer", "exec", "--containall", "--cleanenv", "--no-home", "--net", "--network", "none",
                   "--bind", f"{work}:/work", "--bind", f"{work / 'input'}:/work/input:ro", "--pwd", "/work"]
            if self.library:
                cmd += ["--bind", f"{lib}:/opt/eo/eo_methods.py:ro", "--env", "PYTHONPATH=/opt/eo"]
            return cmd + [self.image, "python", "-"]
        raise ValueError(f"unknown sandbox backend {self.backend!r}")

    def run(self, code: str) -> dict:
        name = f"tvc-{uuid.uuid4().hex[:12]}"
        try:
            p = subprocess.run(self._command(name), input=code, capture_output=True, text=True, errors="replace", timeout=self.timeout)
        except subprocess.TimeoutExpired:
            if self.backend == "docker":  # only ever the container started above
                subprocess.run(["docker", "kill", name], capture_output=True)
            return {"exit_code": None, "stdout": "", "stderr": f"Stopped: the code ran longer than {self.timeout} seconds."}
        except FileNotFoundError as e:
            raise SandboxError(str(e)) from e
        # Docker uses 125 for its own failures; Apptainer uses 255 and prints FATAL.
        if (self.backend == "docker" and p.returncode == 125) or (self.backend == "apptainer" and p.returncode == 255 and "FATAL" in p.stderr):
            raise SandboxError(p.stderr[-2000:])
        return {"exit_code": p.returncode, "stdout": _clip(p.stdout), "stderr": _clip(p.stderr)}


PROBE = """
import json, os, socket
import numpy, rasterio, scipy, xarray
r = {}
try:
    socket.create_connection(("1.1.1.1", 443), 3); r["network"] = True
except OSError: r["network"] = False
try:
    open("/work/input/x", "w"); r["input_writable"] = True
except OSError: r["input_writable"] = False
open("/work/output/probe", "w").write("ok")
try:
    import eo_methods; r["library"] = True
except ImportError: r["library"] = False
# GPG_KEY is the public release key id that the official Python image sets.
r["secrets"] = sorted(k for k in os.environ if k != "GPG_KEY" and any(s in k.upper() for s in ("EVE", "KEY", "TOKEN", "PASSWORD")))
print(json.dumps(r))
"""


def check(sandbox: Sandbox) -> dict:
    """Prove the isolation holds on this machine before any model runs."""
    for d in ("input", "output"):
        (sandbox.work / d).mkdir(parents=True, exist_ok=True)
    res = sandbox.run(PROBE)
    if res["exit_code"] != 0:
        raise SandboxError(res["stderr"])
    got = json.loads(res["stdout"].strip().splitlines()[-1])
    want = {"network": False, "input_writable": False, "library": sandbox.library, "secrets": []}
    if got != want:
        raise SandboxError(f"isolation check failed: {got}")
    return got
