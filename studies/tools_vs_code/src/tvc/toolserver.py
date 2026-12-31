"""MCP server (stdio) for the Tool arm. Wraps the expert library without changing it."""

import functools
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from tvc.library import eo_methods

EXPERT_FUNCTIONS = ("compute_ndwi", "temporal_mean_backscatter", "relative_soil_moisture")


def _host_path(root: Path, path: str, writing: bool) -> str:
    """Map a /work path, as the agent sees it, to the run folder, and refuse anything outside."""
    p = Path(path)
    if not p.is_absolute():
        p = Path("/work") / p
    try:
        real = (root / p.relative_to("/work")).resolve()
    except ValueError:
        raise ValueError(f"{path} is outside /work") from None
    if not real.is_relative_to(root) or (writing and real.is_relative_to(root / "input")):
        raise ValueError(f"{path} is not allowed")
    return str(real)


def build(root: Path) -> FastMCP:
    root = root.resolve()
    server = FastMCP("eo-methods", log_level="ERROR")
    for name in EXPERT_FUNCTIONS:
        fn = getattr(eo_methods, name)

        @functools.wraps(fn)
        def call(*args, _fn=fn, **kw):
            mapped = {k: _host_path(root, v, k == "output_path") for k, v in kw.items()}
            try:
                return {**_fn(**mapped), "output_path": kw["output_path"]}
            except Exception as e:
                raise RuntimeError(f"{type(e).__name__}: {str(e).replace(str(root), '/work')}") from None

        server.add_tool(call, name=name, description=fn.__doc__)
    return server


if __name__ == "__main__":
    build(Path(os.environ["TVC_WORK"])).run()
