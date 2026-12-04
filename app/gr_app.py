"""
app/gr_app.py — Gradio frontend for AgenticEOEcosystem.

Layout   : Chatbot (left) + cumulative agent-steps panel (right), input below.
Streaming: async generator yields (chatbot, steps_markdown, cleared_input,
           steps_history) so both panels update live and steps persist across
           multiple queries within a session.
"""

import argparse
import logging
import os
import re
from types import ModuleType
import base64 as _base64
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
from dotenv import load_dotenv
from PIL import Image

from agenticeoecosystem.definitions import ROOT_DIR
from policy_rag_tab import POLICY_CSS, allowed_paths, build_policy_rag_tab  # app/policy_rag_tab.py
# The EO supervisor (agenticeoecosystem.client.client) starts every MCP server at
# import time, so it is imported lazily: `--policy-only` never loads it, and
# MCP_SERVERS=name1,name2 limits which servers it starts.

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()
logger = logging.getLogger(__name__)

_IMAGE_PATH = ROOT_DIR / "app" / "ESA_philab.png"
_IMAGE_B64 = _base64.b64encode(_IMAGE_PATH.read_bytes()).decode()
_IMAGE_HTML = (
    f'<img src="data:image/png;base64,{_IMAGE_B64}" '
    f'style="height:100px; width:auto; object-fit:contain;">'
)

# Human-readable labels for the supervisor's sub-agent wrapper tools.
_AGENT_LABELS: dict[str, str] = {
    "get_eo_stac_data":       "EO Dashboard / STAC",
    "get_gee_data":           "Google Earth Engine",
    "get_eve_knowledge":      "EVE Knowledge Base",
    "get_eossgraphrag_context": "ESA EO Science Strategy RAG",
    "get_arxiv_data":         "ArXiv Papers",
    "get_gis_analysis":       "GIS Analysis",
}

# Maps each MCP-level tool name → its server label (filled by _agent_client()).
_MCP_SERVER: dict[str, str] = {}
_CLIENT: ModuleType | None = None
_POLICY_ONLY = False  # set by --policy-only: the EO supervisor is never loaded


def _agent_client() -> ModuleType:
    """Import the EO supervisor module once (starts the configured MCP servers)."""
    global _CLIENT
    if _CLIENT is None:
        from agenticeoecosystem.client import client

        _MCP_SERVER.update({
            **{name: "EOdashboard" for name in client._EO_STAC_TOOL_NAMES},
            **{name: "ArXiv"       for name in client._ARXIV_TOOL_NAMES},
            **{name: "GIS"         for name in client._GIS_TOOL_NAMES},
            "download_gee_product": "GEE",
            "retrieve":                 "EVE Retrieval",
            "hybrid_rag_retrieve":      "HybridRAG",
        })
        _CLIENT = client
    return _CLIENT

# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

_IMAGE_PATH_PATTERN = re.compile(r"(\/[^\s]+?\.(?:tif|tiff|png|jpg|jpeg))")


def extract_image_paths(text: str) -> list[Path]:
    """Return all filesystem image paths found in *text* that actually exist."""
    return [Path(m) for m in _IMAGE_PATH_PATTERN.findall(text) if Path(m).exists()]


def strip_image_paths(text: str) -> str:
    """Remove image file paths from text so they don't clutter the chat bubble."""
    return _IMAGE_PATH_PATTERN.sub("", text).strip()


def load_image_for_display(path: Path) -> Image.Image:
    """Load any supported image (including GeoTIFF) as a 512×512 RGB PIL image."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        import rasterio
        with rasterio.open(path) as src:
            img = src.read()
        img = img[:3] if img.shape[0] >= 3 else np.repeat(img, 3, axis=0)
        img = np.transpose(img, (1, 2, 0)).astype(np.float32)
        img -= img.min()
        img /= img.max() + 1e-8
        pil_img = Image.fromarray((img * 255).astype(np.uint8))
    else:
        pil_img = Image.open(path).convert("RGB")

    return pil_img.resize((512, 512), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Streaming response generator
# ---------------------------------------------------------------------------

async def respond(message: str, chat_history: list[dict], steps_history: str):
    """
    Async generator consumed by Gradio's streaming event listener.
    Yields: (updated_chat_history, steps_markdown, cleared_input, steps_history)

    steps_history persists across queries in the session via gr.State so the
    steps panel accumulates a trace of all tool calls made so far.

    Message types from supervisor_agent.astream():
    - msg has tool_calls  →  supervisor dispatching to a sub-agent
    - msg.type == "tool"  →  sub-agent returned; _step_log has new MCP entries
    - msg.type == "ai"    →  final answer text

    Some changes
    ─────────────────────
    1. messages_for_agent is built from chat_history AFTER the user message is
       appended, but BEFORE the empty assistant placeholder — so the agent never
       sees a trailing empty assistant turn.
    2. Only string content is forwarded to the agent; image entries in history
       are skipped so the LLM context stays clean.
    3. Image paths are extracted from the raw response and then stripped from
       the visible chat bubble text.
    """
    if not message.strip():
        yield chat_history, _render_steps(steps_history), "", steps_history
        return

    if _POLICY_ONLY:
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "The EO Agent is disabled in --policy-only mode."},
        ]
        yield chat_history, _render_steps(steps_history), "", steps_history
        return
    client = _agent_client()
    client.reset_step_log()
    step_cursor = 0

    query_num = steps_history.count("---") + 1
    steps_acc = (
        steps_history
        + f"\n\n---\n**Query {query_num}:** "
        f"*{message[:60]}{'...' if len(message) > 60 else ''}*\n"
    )

    # 1. Show user message immediately.
    chat_history = chat_history + [{"role": "user", "content": message}]
    yield chat_history, _render_steps(steps_acc), "", steps_acc

    # 2. Build agent message list — skip non-string content (images in history).
    messages_for_agent = [
        {"role": t["role"], "content": t["content"]}
        for t in chat_history
        if isinstance(t["content"], str)
    ]

    # 3. Add empty assistant placeholder shown while the agent runs.
    chat_history = chat_history + [{"role": "assistant", "content": ""}]

    try:
        async for chunk in client.supervisor_agent.astream(
            {"messages": messages_for_agent},
            config={"recursion_limit": 50},
        ):
            for update in chunk.values():
                for msg in update.get("messages", []):

                    # Supervisor dispatching to a sub-agent.
                    if getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            label = _AGENT_LABELS.get(tc["name"], tc["name"])
                            steps_acc += f"\n**→ {label}**"
                        chat_history[-1] = {
                            "role": "assistant",
                            "content": f"*Calling **{label}**…*",
                        }
                        yield chat_history, _render_steps(steps_acc), "", steps_acc

                    # Sub-agent returned; drain new _step_log entries.
                    elif msg.type == "tool":
                        new_entries = client._step_log[step_cursor:]
                        step_cursor = len(client._step_log)
                        for entry in new_entries:
                            fn     = entry.get("function_name", "?")
                            args   = entry.get("arguments", {})
                            server = _MCP_SERVER.get(fn, "?")
                            steps_acc += f"\n- [{server}] `{fn}({_format_args(args)})`"
                        yield chat_history, _render_steps(steps_acc), "", steps_acc

                    # Final answer from supervisor.
                    elif msg.type == "ai" and msg.content:
                        content = msg.content
                        # Flatten list-of-blocks responses.
                        if isinstance(content, list):
                            content = "\n".join(
                                c.get("text", str(c)) if isinstance(c, dict) else str(c)
                                for c in content
                            )
                        content = str(content)

                        # Extract paths BEFORE stripping them from visible text.
                        image_paths = extract_image_paths(content)
                        clean_content = strip_image_paths(content)

                        chat_history[-1] = {"role": "assistant", "content": clean_content}
                        yield chat_history, _render_steps(steps_acc), "", steps_acc

                        # Append each satellite image as a separate assistant bubble.
                        for path in image_paths:
                            try:
                                pil_img = load_image_for_display(path)
                                # Write to a named temp file that outlives this scope.
                                tmp = tempfile.NamedTemporaryFile(
                                    suffix=".png", delete=False, dir=tempfile.gettempdir()
                                )
                                pil_img.save(tmp.name)
                                tmp.close()
                                # Gradio Chatbot accepts {"path": ...} for inline media.
                                chat_history.append({
                                    "role": "assistant",
                                    "content": {"path": tmp.name},
                                })
                            except Exception as exc:
                                logger.error("Error loading image %s: %s", path, exc)
                                chat_history.append({
                                    "role": "assistant",
                                    "content": f"*(Could not display image: {path.name})*",
                                })
                            yield chat_history, _render_steps(steps_acc), "", steps_acc

    except Exception as exc:
        logger.exception("Error during agent run")
        chat_history[-1] = {"role": "assistant", "content": f"**Error:** {exc}"}
        yield chat_history, _render_steps(steps_acc), "", steps_acc
        return

    yield chat_history, _render_steps(steps_acc), "", steps_acc


def _format_args(args: dict) -> str:
    """Compact argument summary; values are truncated to 50 chars."""
    parts = []
    for k, v in args.items():
        v_str = str(v)
        if len(v_str) > 50:
            v_str = v_str[:47] + "..."
        parts.append(f"{k}={v_str!r}")
    return ", ".join(parts)


def _render_steps(steps_acc: str) -> str:
    return steps_acc.strip() if steps_acc.strip() else "_No tool calls yet._"


# ---------------------------------------------------------------------------
# Clear handler
# ---------------------------------------------------------------------------

def clear_conversation():
    return [], "_No tool calls yet._", "", ""


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="sky",
    font=["Inter", "Arial", "sans-serif"],
    font_mono=["Fira Code", "Courier New", "monospace"],
)

_CSS = """
.gradio-container { max-width: 100% !important; }
#app-header  { border-bottom: 2px solid #2563eb; margin-bottom: 8px; padding-bottom: 10px; }
#chatbot     { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }
#steps-panel {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.83rem;
    height: calc(100vh - 300px);
    overflow-y: auto;
}
#msg-input textarea { border: 1px solid #cbd5e1 !important; border-radius: 8px !important; }
#clear-btn { min-width: 70px; }

/* Landing page */
#landing-title { text-align: center; margin-top: 24px; }
#landing-cards { max-width: 980px; margin: 12px auto 0; gap: 24px; }
.landing-card {
    background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 16px;
    padding: 20px; gap: 12px;
}
.landing-btn {
    background: #e0f2fe !important; color: #075985 !important;
    border: 1px solid #7dd3fc !important; border-radius: 12px !important;
    font-size: 1.25rem !important; font-weight: 600 !important;
    min-height: 96px; box-shadow: 0 1px 2px rgba(14, 116, 144, 0.08);
    transition: background 0.15s, box-shadow 0.15s, transform 0.15s;
}
.landing-btn:hover {
    background: #bae6fd !important;
    box-shadow: 0 4px 14px rgba(14, 116, 144, 0.18); transform: translateY(-1px);
}
.landing-desc { color: #334155; font-size: 0.95rem; text-align: center; }
.dark .landing-card { background: #0c1a2b; border-color: #0c4a6e; }
.dark .landing-btn { background: #0c4a6e !important; color: #e0f2fe !important; border-color: #0369a1 !important; }
.dark .landing-btn:hover { background: #075985 !important; }
.dark .landing-desc { color: #cbd5e1; }
""" + POLICY_CSS


def build_app(policy_only: bool = False) -> gr.Blocks:
    with gr.Blocks(title="EO Agent", fill_height=True) as demo:

        # ── Header ──────────────────────────────────────────────────────────
        with gr.Row(elem_id="app-header"):
            with gr.Column(scale=1):
                gr.HTML(_IMAGE_HTML)
            with gr.Column(scale=9):
                gr.Markdown(
                    "## 🌍 Earth Observation Agent\n"
                    "Satellite data, EO narratives, scientific papers, GIS analysis, "
                    "ESA knowledge and EO-relevant policies."
                )

        with gr.Tabs(selected="home", elem_id="main-tabs") as tabs:
            # ── Landing page ────────────────────────────────────────────────
            with gr.Tab("Home", id="home"):
                gr.Markdown("### What would you like to do?", elem_id="landing-title")
                with gr.Row(elem_id="landing-cards", equal_height=True):
                    with gr.Column(elem_classes=["landing-card"], visible=not policy_only):
                        open_agent = gr.Button(
                            "🛰️  EO Agent", elem_classes=["landing-btn"], size="lg"
                        )
                        gr.Markdown(
                            "Find and download satellite imagery, explore EO Dashboard "
                            "narratives and STAC data, search arXiv papers and run GIS analyses.",
                            elem_classes=["landing-desc"],
                        )
                    with gr.Column(elem_classes=["landing-card"]):
                        open_policy = gr.Button(
                            "📜  ESA SEF Policy Agent", elem_classes=["landing-btn"], size="lg"
                        )
                        gr.Markdown(
                            "Policy analysis for the ESA Stakeholder Engagement Facility (SEF): "
                            "ask EVE about 169 EU, international and national policies, filter "
                            "by theme, type, application area or date, and get answers that cite "
                            "the source PDF pages.",
                            elem_classes=["landing-desc"],
                        )

            with gr.Tab("EO Agent", id="agent", visible=not policy_only):
                # Persistent cumulative step trace.
                steps_history = gr.State("")

                # ── Main area ───────────────────────────────────────────────────────
                with gr.Row(equal_height=True):
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            value=[],
                            elem_id="chatbot",
                            show_label=False,
                            height="calc(100vh - 300px)",
                            placeholder=(
                                "**EO Agent ready.**  \n"
                                "Example: *Find a narrative about drought, get its "
                                "collection codes, and retrieve 3 data items.*"
                            ),
                        )
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("#### Agent Steps")
                        steps_box = gr.Markdown(
                            value="_No tool calls yet._",
                            elem_id="steps-panel",
                        )

                # ── Input row ───────────────────────────────────────────────────────
                with gr.Row(elem_id="msg-row"):
                    with gr.Column(scale=9):
                        msg_input = gr.Textbox(
                            placeholder="Ask a question about Earth Observation...",
                            show_label=False,
                            lines=1,
                            max_lines=5,
                            elem_id="msg-input",
                            autofocus=True,
                            submit_btn=True,
                        )
                    with gr.Column(scale=1, min_width=80):
                        clear_btn = gr.Button("Clear", elem_id="clear-btn", size="sm")

                # ── Event wiring ────────────────────────────────────────────────────
                msg_input.submit(
                    fn=respond,
                    inputs=[msg_input, chatbot, steps_history],
                    outputs=[chatbot, steps_box, msg_input, steps_history],
                )
                clear_btn.click(
                    fn=clear_conversation,
                    inputs=None,
                    outputs=[chatbot, steps_box, msg_input, steps_history],
                    queue=False,
                )


            with gr.Tab("ESA SEF Policy Agent", id="policy"):
                build_policy_rag_tab(demo)

        open_agent.click(lambda: gr.Tabs(selected="agent"), outputs=tabs, queue=False)
        open_policy.click(lambda: gr.Tabs(selected="policy"), outputs=tabs, queue=False)

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from agenticeoecosystem.utils.logging import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Gradio frontend for AgenticEOEcosystem")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--root-path", default=os.getenv("GRADIO_ROOT_PATH"),
        help="Public path prefix when served behind a proxy, e.g. /neohpc-phi-gpu-05/7860 "
             "for the phi-gateway (default: $GRADIO_ROOT_PATH, else none).",
    )
    parser.add_argument(
        "--policy-only", action="store_true",
        help="Serve only the ESA SEF Policy Agent tab; skip the EO supervisor and its MCP servers.",
    )
    args = parser.parse_args()
    _POLICY_ONLY = args.policy_only

    if not args.policy_only:
        _agent_client()  # start MCP servers up front, as before
    demo = build_app(policy_only=args.policy_only)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=False,
        theme=_THEME,
        css=_CSS,
        allowed_paths=allowed_paths(),
        root_path=args.root_path,
    )