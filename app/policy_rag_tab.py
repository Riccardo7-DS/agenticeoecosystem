"""Gradio tab "ESA SEF Policy Agent": EVE answers questions on the policy corpus of the
ESA Stakeholder Engagement Facility (SEF), grounded on retrieved passages.

Layout: full-width chat; each answer is followed by a collapsible "Sources" message
with one card per passage; citations [n] in the answer link to the local PDF at the
cited page. Filters sit in a collapsible bar whose title summarises what is active.

Kept separate from gr_app.py so the main EO-agent chat works even when the
`policy_rag` package or its index is unavailable — the tab then shows why.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from dataclasses import replace
from datetime import datetime
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import gradio as gr

logger = logging.getLogger(__name__)

_EXAMPLES = [
    "Which EU policies explicitly refer to Copernicus or satellite Earth Observation?",
    "What monitoring obligations does the Nature Restoration Law set, and how could EO support them?",
    "Which policies require flood hazard and risk maps?",
    "What does the Paris Agreement say about systematic observation?",
    # Policies together with SEFMAP records
    "Which EU policies require soil monitoring, and which ESA project outputs could support them?",
    "The Nature Restoration Regulation needs ecosystem monitoring: what stakeholder requirements and EO products relate to that?",
    "What do stakeholders need for water quality, and which policies set water-quality obligations?",
    "For the Food Systems theme, which policies, projects and outputs are relevant?",
    # Project outputs
    "Which project outputs provide soil organic carbon data, and at what resolution?",
    "Is there an open-access product for surface water extent or water levels?",
    "Which outputs use Sentinel-1 SAR data?",
    "What crop or cereal mapping products exist, and how often are they updated?",
    "Which outputs offer an API or direct download for the agriculture sector?",
    # Stakeholder requirements
    "What do stakeholders require for drought monitoring?",
    "Which high-priority, short-term (1-5 years) requirements concern inland water?",
    "What did stakeholders ask for at the Eurosite Annual Meeting 2026?",
    "What EO needs do conservation site managers have?",
    "Which requirements ask for cloud-independent monitoring, for example of aquaculture ponds?",
    # Satellite missions
    "Which planned missions carry radar or L-band instruments?",
    "What is CO2M for, and what is its status?",
    "Which planned Copernicus expansion missions could support land surface temperature or soil moisture?",
    # Projects
    "Which active ESA projects work on ecosystems and biodiversity?",
    "What projects is VITO the prime contractor for?",
    "Which projects cover coastal or marine application areas?",
]
_SNIPPET_CHARS = 260
_CITATION_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;–-]\s*\d{1,2})*)\](?!\()")
# Relative (no leading slash) so links also work when the app is served under a path
# prefix, e.g. behind the phi-gateway at /neohpc-phi-gpu-05/7860/.
_FILE_ROUTE = "gradio_api/file="
_STORE_KEY = "sef-policy-agent-conversations"
_MAX_CONVERSATIONS = 25

try:
    from agenticeoecosystem.agents.policy_rag_agent import (
        SearchFilters,
        get_policy_catalogue,
        get_policy_qa_agent,
        policy_pdf_dir,
    )
    from policy_rag.qa import is_record, message_text, record_filters_for, record_url
    from policy_rag.records import ENTITIES

    _IMPORT_ERROR: Exception | None = None
except ImportError as exc:  # policy_rag not installed in this environment
    _IMPORT_ERROR = exc


def allowed_paths() -> list[str]:
    """Directories Gradio may serve (the policy PDFs), for `demo.launch(allowed_paths=...)`."""
    if _IMPORT_ERROR is not None:
        return []
    return [str(policy_pdf_dir())]


def _facets() -> dict[str, Any]:
    empty: dict[str, Any] = {
        "jurisdictions": [], "type_families": [], "themes": [],
        "application_areas": [], "year_range": [1950, 2026],
    }
    if _IMPORT_ERROR is not None:
        return empty
    try:
        facets = get_policy_catalogue().facet_values()
    except Exception as exc:
        logger.warning("Policy catalogue unavailable: %s", exc)
        return empty
    return {**empty, **{k: v for k, v in facets.items() if v}}


def _warm_up() -> None:
    """Load the embedder, reranker and index in the background so the first query is fast."""
    try:
        get_policy_qa_agent().engine.warm_up()
        logger.info("ESA SEF Policy Agent ready")
    except Exception as exc:
        logger.warning("ESA SEF Policy Agent warm-up failed: %s", exc)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _record_types() -> list[tuple[str, str]]:
    """(label, entity key) choices for the SEFMAP record-type filter."""
    if _IMPORT_ERROR is not None:
        return []
    return [(spec.label, key) for key, spec in ENTITIES.items()]


def _source_link(payload: dict[str, Any]) -> tuple[str, str]:
    """(url, label): the local PDF at the cited page when available, else the web source."""
    if payload.get("kind") == "record":
        url = record_url(payload)
        return url, "Open link ↗" if url else ""
    pdf = policy_pdf_dir() / f"{payload['policy_id']}.pdf"
    if pdf.exists():
        if payload.get("kind") == "catalogue":
            return f"{_FILE_ROUTE}{pdf}", "Open PDF ↗"
        page = payload.get("page_start", 1)
        return f"{_FILE_ROUTE}{pdf}#page={page}", f"Open PDF at p. {page} ↗"
    url = payload.get("document_url") or payload.get("catalogue_url", "")
    return url, "Open source ↗" if url else ""


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _SNIPPET_CHARS:
        text = text[:_SNIPPET_CHARS].rsplit(" ", 1)[0] + " …"
    return text


def _record_card(rank: int, payload: dict[str, Any]) -> str:
    facts = " · ".join(
        x for x in (
            payload.get("status"),
            ", ".join(payload.get("themes") or []),
            ", ".join(payload.get("sectors") or []),
        ) if x
    )
    url, label = _source_link(payload)
    link = f" · [{label}]({url})" if url else ""
    # the card starts with "<type>: <title>", already shown in the header
    body = payload["text"].split("\n", 1)[-1]
    return (
        f"**[{rank}] {payload['entity_label']}: {payload['title']}** · ID {payload['record_id']}\n"
        f"<small>{facts}</small>\n"
        f"SEFMAP record{link}\n\n"
        f"> {_snippet(body)}"
    )


def _source_card(rank: int, payload: dict[str, Any]) -> str:
    if payload.get("kind") == "record":
        return _record_card(rank, payload)
    facts = " · ".join(
        x for x in (
            payload.get("policy_type"),
            payload.get("jurisdiction"),
            payload.get("entry_into_force") and f"in force {payload['entry_into_force']}",
            ", ".join(payload.get("themes") or []),
        ) if x
    )
    where = (
        "Curated catalogue record"
        if payload.get("kind") == "catalogue"
        else f"p. {payload['page_start']}"
        if payload["page_start"] == payload["page_end"]
        else f"pp. {payload['page_start']}–{payload['page_end']}"
    )
    url, label = _source_link(payload)
    link = f" · [{label}]({url})" if url else ""
    return (
        f"**[{rank}] {payload['title']}** · ID {payload['policy_id']}\n"
        f"<small>{facts}</small>\n"
        f"{where}{link}\n\n"
        f"> {_snippet(payload['text'])}"
    )


def _sources_message(hits: Sequence[Any], search_query: str = "") -> dict[str, Any]:
    cards = "\n\n---\n\n".join(_source_card(i, h.payload) for i, h in enumerate(hits, start=1))
    if search_query:
        cards = f"🔎 _Searched for:_ **{search_query}**\n\n---\n\n{cards}"
    return {
        "role": "assistant",
        "content": cards,
        "metadata": {"title": f"📚 Sources ({len(hits)})", "status": "done"},
    }


def link_citations(answer: str, hits: Sequence[Any]) -> str:
    """Turn [1], [2, 3] into links to the cited passage (with a tooltip naming it)."""

    def replace(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        if not all(1 <= n <= len(hits) for n in numbers):
            return match.group(0)
        parts = []
        for n in numbers:
            payload = hits[n - 1].payload
            url, _ = _source_link(payload)
            title = payload["title"].replace('"', "'")
            if payload.get("kind") == "record":
                title = f"{payload['entity_label']}: {title}"
            elif payload.get("kind") != "catalogue":
                title += f", p. {payload['page_start']}"
            parts.append(f'[[{n}]]({url} "{title}")' if url else f"[{n}]")
        return "".join(parts)

    return _CITATION_RE.sub(replace, answer)


def _history_for_model(chat_history: list[dict]) -> list[dict[str, Any]]:
    """Conversation turns without the collapsible source cards. `PolicyQAAgent` then keeps
    only text, removes old [n] citations and trims to the configured number of turns."""
    return [t for t in chat_history if not (t.get("metadata") or {}).get("title")]


# ---------------------------------------------------------------------------
# Conversations saved in the browser (gr.BrowserState -> localStorage)
# ---------------------------------------------------------------------------

def _browser_secret() -> str:
    """Fixed key so conversations saved in the browser stay readable after an app restart
    (Gradio's default is a new random key per launch). Override per deployment."""
    return os.getenv("POLICY_AGENT_BROWSER_SECRET", "sef-policy-agent-local-browser-store")


def _conversation_title(chat: list[dict]) -> str:
    for turn in chat:
        if turn.get("role") == "user":
            text = " ".join((message_text(turn.get("content")) or "").split())
            if text:
                return text if len(text) <= 60 else text[:57].rsplit(" ", 1)[0] + "…"
    return "Untitled conversation"


def _conversation_choices(store: list[dict]) -> list[tuple[str, str]]:
    return [(f"{c['title']}  ·  {c['updated'].replace('T', ' ')}", c["id"]) for c in store]


def save_conversation(chat: list[dict], store: list[dict] | None, current_id: str | None):
    """Insert or update the current conversation at the top of the saved list."""
    store = list(store or [])
    if not chat:
        return store, gr.update(), current_id
    current_id = current_id or uuid.uuid4().hex[:12]
    entry = {
        "id": current_id,
        "title": _conversation_title(chat),
        "updated": datetime.now().isoformat(timespec="minutes"),
        "messages": chat,
    }
    store = [entry, *(c for c in store if c["id"] != current_id)][:_MAX_CONVERSATIONS]
    return store, gr.update(choices=_conversation_choices(store), value=current_id), current_id


def _relative_links(messages: list[dict]) -> list[dict]:
    """Rewrite PDF links saved by older versions ("(/gradio_api/file=...") to relative ones."""
    fixed = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            content = content.replace("(/gradio_api/file=", f"({_FILE_ROUTE}")
        elif isinstance(content, list):
            content = [
                {**part, "text": part["text"].replace("(/gradio_api/file=", f"({_FILE_ROUTE}")}
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
        fixed.append({**message, "content": content})
    return fixed


def load_latest(store: list[dict] | None):
    store = list(store or [])
    if not store:
        return [], gr.update(choices=[], value=None), None
    latest = store[0]
    return (
        _relative_links(latest["messages"]),
        gr.update(choices=_conversation_choices(store), value=latest["id"]),
        latest["id"],
    )


def open_conversation(conversation_id: str | None, store: list[dict] | None):
    for conversation in store or []:
        if conversation["id"] == conversation_id:
            return _relative_links(conversation["messages"]), conversation_id
    return [], None


def delete_conversation(current_id: str | None, store: list[dict] | None):
    store = [c for c in (store or []) if c["id"] != current_id]
    chat, dropdown, latest_id = load_latest(store)
    return store, chat, dropdown, latest_id


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def _build_filters(
    jurisdictions: list[str],
    type_families: list[str],
    themes: list[str],
    application_areas: list[str],
    year_from: float | None,
    year_to: float | None,
    year_bounds: tuple[int, int],
    include_forthcoming: bool,
    eo_context_only: bool,
    catalogue_only: bool,
) -> SearchFilters:
    lo, hi = int(year_from or year_bounds[0]), int(year_to or year_bounds[1])
    year_active = (lo, hi) != tuple(year_bounds)
    return SearchFilters(
        jurisdictions=tuple(jurisdictions or ()),
        type_families=tuple(type_families or ()),
        themes=tuple(themes or ()),
        application_areas=tuple(application_areas or ()),
        year_from=lo if year_active else None,
        year_to=hi if year_active else None,
        include_forthcoming=include_forthcoming,
        eo_context_only=eo_context_only,
        kind="catalogue" if catalogue_only else None,
    )


def _record_filters(
    filters: SearchFilters, include_records: bool, record_types: list[str]
) -> Any:
    """RecordFilters for this query, or None when SEFMAP records are left out (unchecked,
    or a policy-only filter such as jurisdiction or year is set)."""
    if not include_records or _IMPORT_ERROR is not None:
        return None
    base = record_filters_for(filters)
    if base is None:
        return None
    return replace(base, entities=tuple(record_types or ()))


def _records_note(filters: SearchFilters, include_records: bool, record_types: list[str]) -> str:
    if not include_records:
        return "policies only"
    if _record_filters(filters, include_records, record_types) is None:
        return "SEFMAP records off (policy-only filter)"
    labels = dict((key, label) for label, key in _record_types())
    if record_types:
        return "+ SEFMAP " + ", ".join(labels.get(t, t) for t in record_types)
    return ""


def _filter_summary(
    filters: SearchFilters, include_records: bool = True, record_types: list[str] | None = None
) -> str:
    parts = [
        *filters.jurisdictions, *filters.type_families, *filters.themes, *filters.application_areas,
    ]
    if filters.year_from is not None:
        span = f"in force {filters.year_from}–{filters.year_to}"
        parts.append(span + (" + forthcoming" if filters.include_forthcoming else ""))
    if filters.eo_context_only:
        parts.append("with EO references")
    if filters.kind == "catalogue":
        parts.append("curated notes only")
    note = _records_note(filters, include_records, record_types or [])
    if not parts and not note:
        return "_No filters: searching all policies and SEFMAP records._"
    return "**Active:** " + " · ".join([*parts, *([note] if note else [])])


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _make_handlers(year_bounds: tuple[int, int]):
    def summarise(*filter_values: Any) -> Any:
        filters = _build_filters(*filter_values[:6], year_bounds, *filter_values[6:9])
        return _filter_summary(filters, *filter_values[9:11])

    def respond_policy(
        message: str,
        chat_history: list[dict],
        top_k: int,
        jurisdictions: list[str],
        type_families: list[str],
        themes: list[str],
        application_areas: list[str],
        year_from: float | None,
        year_to: float | None,
        include_forthcoming: bool,
        eo_context_only: bool,
        catalogue_only: bool,
        include_records: bool = True,
        record_types: list[str] | None = None,
    ) -> Iterator[tuple[list[dict], str]]:
        """Stream EVE's grounded answer, then append the sources. Yields (chat, cleared_input)."""
        if not message.strip():
            yield chat_history, ""
            return
        prior = _history_for_model(chat_history)
        chat_history = [*chat_history, {"role": "user", "content": message}]
        chat_history.append({"role": "assistant", "content": "*Searching the policy corpus…*"})
        yield chat_history, ""

        if _IMPORT_ERROR is not None:
            chat_history[-1]["content"] = (
                f"**ESA SEF Policy Agent unavailable:** {_IMPORT_ERROR}. "
                "Install it with `uv pip install -e ../sef/services/policy_rag`."
            )
            yield chat_history, ""
            return
        try:
            agent = get_policy_qa_agent()
            filters = _build_filters(
                jurisdictions, type_families, themes, application_areas, year_from, year_to,
                year_bounds, include_forthcoming, eo_context_only, catalogue_only,
            )
            search_query = message
            if prior:
                chat_history[-1]["content"] = "*Reading the conversation…*"
                yield chat_history, ""
                search_query = agent.condense_question(message, prior)
                chat_history[-1]["content"] = f"*Searching for:* **{search_query}**"
                yield chat_history, ""
            record_filters = _record_filters(filters, include_records, record_types or [])
            hits = agent.retrieve(
                search_query,
                filters=filters,
                top_k=int(top_k),
                record_filters=record_filters,
                include_records=record_filters is not None,
            )
            if not hits:
                chat_history[-1]["content"] = (
                    "No passages match these filters. Try removing some of them.  \n"
                    f"{_filter_summary(filters, include_records, record_types)}"
                )
                yield chat_history, ""
                return
            n_records = sum(is_record(h) for h in hits)
            extra = f" and {n_records} SEFMAP records" if n_records else ""
            chat_history[-1]["content"] = (
                f"*EVE is reading {len(hits) - n_records} passages{extra}…*"
            )
            yield chat_history, ""

            answer = ""
            for delta in agent.stream(message, hits, history=prior):
                answer += delta
                chat_history[-1]["content"] = answer
                yield chat_history, ""
            chat_history[-1]["content"] = (
                link_citations(answer, hits) if answer else "_EVE returned an empty answer._"
            )
            chat_history.append(
                _sources_message(hits, search_query if search_query != message else "")
            )
            yield chat_history, ""
        except Exception as exc:
            logger.exception("ESA SEF Policy Agent query failed")
            chat_history[-1]["content"] = f"**Error:** {exc}"
            yield chat_history, ""

    return summarise, respond_policy


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

POLICY_CSS = """
#policy-chat .prose, #policy-chat .message-content { font-size: 15px; line-height: 1.6; }
#policy-chat .prose { max-width: 78ch; }
#policy-chat .prose blockquote {
    margin: 4px 0 2px; padding: 2px 10px; border-left: 3px solid #93c5fd;
    color: #475569; font-size: 0.9em;
}
#policy-chat .prose hr { margin: 10px 0; border-color: #e2e8f0; }
#policy-chat .prose small { color: #64748b; }
#policy-filters {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 12px 14px; gap: 10px;
    max-height: calc(100vh - 230px); overflow-y: auto;
}
#policy-filters h3 { margin: 0; }
#policy-filter-summary { font-size: 0.85rem; color: #0369a1; }
.dark #policy-filters { background: #0f172a; border-color: #1e293b; }
"""


def build_policy_rag_tab(demo: gr.Blocks) -> None:
    """Render the ESA SEF Policy Agent tab inside an open `gr.Tab`; `demo` is used to restore the
    last saved conversation when the page loads."""
    if _IMPORT_ERROR is None:
        threading.Thread(target=_warm_up, daemon=True, name="policy-agent-warmup").start()
    facets = _facets()
    year_bounds = (int(facets["year_range"][0]), int(facets["year_range"][1]))
    summarise, respond_policy = _make_handlers(year_bounds)

    with gr.Row(equal_height=False):
        # ── Left: filter panel ──────────────────────────────────────────────
        with gr.Column(scale=1, min_width=280, elem_id="policy-filters"):
            gr.Markdown("### Conversations")
            conversations = gr.Dropdown(
                choices=[], value=None, label="Saved in this browser", interactive=True,
            )
            with gr.Row():
                new_chat = gr.Button("＋ New chat", size="sm", variant="primary")
                delete_chat = gr.Button("Delete", size="sm", variant="secondary")
            gr.Markdown("### Filters")
            summary = gr.Markdown(_filter_summary(SearchFilters()), elem_id="policy-filter-summary")
            # SEFMAP record controls first, so they are visible without scrolling the panel.
            include_records = gr.Checkbox(
                True,
                label="Include SEFMAP records (projects, outputs, missions, requirements)",
            )
            record_types = gr.Dropdown(
                _record_types(), multiselect=True, label="SEFMAP record types (default: all)",
            )
            jurisdictions = gr.Dropdown(facets["jurisdictions"], multiselect=True, label="Jurisdiction")
            type_families = gr.Dropdown(facets["type_families"], multiselect=True, label="Type of policy")
            themes = gr.Dropdown(facets["themes"], multiselect=True, label="Theme")
            application_areas = gr.Dropdown(
                facets["application_areas"], multiselect=True, label="Application area"
            )
            with gr.Row():
                year_from = gr.Number(
                    year_bounds[0], label="In force from", precision=0,
                    minimum=year_bounds[0], maximum=year_bounds[1], min_width=100,
                )
                year_to = gr.Number(
                    year_bounds[1], label="to", precision=0,
                    minimum=year_bounds[0], maximum=year_bounds[1], min_width=100,
                )
            include_forthcoming = gr.Checkbox(True, label="Include forthcoming")
            eo_context_only = gr.Checkbox(False, label="Only with curated Space / EO references")
            catalogue_only = gr.Checkbox(False, label="Search curated notes only")
            top_k = gr.Slider(2, 12, value=6, step=1, label="Passages")
            reset = gr.Button("Reset filters", size="sm", variant="secondary")

        # ── Right: conversation ─────────────────────────────────────────────
        with gr.Column(scale=4):
            gr.Markdown(
                "### ESA SEF Policy Agent\n"
                "Policy analysis for the **ESA Stakeholder Engagement Facility (SEF)**, answered "
                "by **EVE** from 169 EU, international and national policies and the SEFMAP "
                "records of ESA projects, project outputs, satellite missions and stakeholder "
                "requirements. "
                "Citations **[n]** open the PDF at the cited page; expand **📚 Sources** under an "
                "answer to see every passage and record."
            )
            chatbot = gr.Chatbot(
                value=[],
                elem_id="policy-chat",
                show_label=False,
                layout="panel",
                buttons=["copy", "copy_all"],
                height="calc(100vh - 380px)",
                placeholder="**ESA SEF Policy Agent ready.**  \nAsk a question, or try one of the examples below. Follow-up questions keep the context of the conversation.",
            )
            with gr.Row():
                with gr.Column(scale=9):
                    msg = gr.Textbox(
                        placeholder="Ask a policy question…",
                        show_label=False,
                        lines=1,
                        max_lines=5,
                        submit_btn=True,
                    )
            gr.Examples(_EXAMPLES, inputs=msg, examples_per_page=8)

    filter_inputs = [
        jurisdictions, type_families, themes, application_areas, year_from, year_to,
        include_forthcoming, eo_context_only, catalogue_only, include_records, record_types,
    ]
    for component in filter_inputs:
        component.change(summarise, inputs=filter_inputs, outputs=summary, queue=False)
    reset.click(
        lambda: (
            [], [], [], [], year_bounds[0], year_bounds[1], True, False, False, True, [], 6,
        ),
        outputs=[*filter_inputs, top_k],
        queue=False,
    )
    store = gr.BrowserState([], storage_key=_STORE_KEY, secret=_browser_secret())
    current_id = gr.State(None)

    msg.submit(
        respond_policy,
        inputs=[msg, chatbot, top_k, *filter_inputs],
        outputs=[chatbot, msg],
    ).then(
        save_conversation,
        inputs=[chatbot, store, current_id],
        outputs=[store, conversations, current_id],
    )
    conversations.input(
        open_conversation, inputs=[conversations, store], outputs=[chatbot, current_id]
    )
    new_chat.click(
        lambda: ([], gr.update(value=None), None, ""),
        outputs=[chatbot, conversations, current_id, msg],
        queue=False,
    )
    delete_chat.click(
        delete_conversation,
        inputs=[current_id, store],
        outputs=[store, chatbot, conversations, current_id],
    )
    demo.load(load_latest, inputs=store, outputs=[chatbot, conversations, current_id])
