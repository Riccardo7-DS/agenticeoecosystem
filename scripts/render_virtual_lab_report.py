"""
render_virtual_lab_report.py — Turn a Virtual Lab result JSON into a readable Markdown report.

Input is the file written by run_virtual_lab_example.py (or any JSON with
`lab_record` and `ledger` keys). The report has:
  1. a summary (question, outcome, total time, calls, tokens),
  2. a timeline of phases with durations, LLM calls and tokens,
  3. what each participant said at each step (proposals, validator findings,
     critiques, revisions), in the order it happened,
  4. the final decision and experiment plan,
  5. every grounding tool call.

Phase durations come from ledger entry timestamps (logged when each phase
ends). Runs recorded after per-call timing was added also show the duration
of every LLM call.

Run:
    uv run python scripts/render_virtual_lab_report.py logs/virtual_lab_emsr859_<...>.json [-o report.md]
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

PHASE_TITLES = {
    "r0.formulate": "Phase A — PI formulates the problem",
    "r0.propose": "Phase B — independent proposals",
    "critique": "Phase C — critique",
    "revise": "Phase C — revision",
    "literature": "Literature check",
    "final": "Phase D — decision and experiment design",
}


def _phase_key(step: str | None) -> str:
    """'r1.revise.sar_specialist' -> 'r1.revise'; every 'final.*' step -> 'final'."""
    if not step:
        return "?"
    parts = step.split(".")
    return "final" if parts[0] == "final" else ".".join(parts[:2])


def _phase_title(key: str) -> str:
    if key in PHASE_TITLES:
        return PHASE_TITLES[key]
    round_, _, kind = key.partition(".")
    return f"{PHASE_TITLES.get(kind, kind)} (round {round_.lstrip('r')})"


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _fmt_s(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def _bullets(items, indent: str = "") -> list[str]:
    return [f"{indent}- {item}" for item in items] or [f"{indent}- _(none)_"]


def _evidence_counts(evidence: list[dict]) -> str:
    counts = Counter(e["kind"] for e in evidence)
    return ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items())) or "none"


def _render_hypotheses(hypotheses: list[dict]) -> list[str]:
    out = []
    for h in hypotheses:
        out += [f"- **{h['id']}** ({h.get('status', '?')}): {h['statement']}",
                f"  - _Prediction:_ {h.get('prediction', '')}",
                f"  - _Falsified if:_ {h.get('falsification', '')}"]
    return out or ["- _(none)_"]


def _render_datasets(datasets: list[dict]) -> list[str]:
    rows = ["| Dataset | Role | Observable |", "|---|---|---|"]
    rows += [f"| {d['name']} | {d.get('role', '')} | {d.get('observable', '')} |" for d in datasets]
    return rows


def _render_proposal(p: dict) -> list[str]:
    out = [f"**Summary:** {p['summary']}", "",
           f"Confidence: **{p.get('confidence', '?')}** · Evidence: {_evidence_counts(p.get('evidence', []))}"]
    if p.get("changes_from_previous"):
        out += ["", f"**What changed since the previous round:** {p['changes_from_previous']}"]
    out += ["", "_Hypotheses_", *_render_hypotheses(p.get("hypotheses", [])),
            "", "_Datasets_", "", *_render_datasets(p.get("datasets", [])),
            "", "_Methods_", *_bullets(p.get("methods", []))]
    if p.get("limitations"):
        out += ["", "_Limitations_", *_bullets(p["limitations"])]
    return out


def _render_issues(issues: list[dict]) -> list[str]:
    if not issues:
        return ["- _no issues_"]
    out = []
    for i in issues:
        out.append(f"- **[{i['severity']}] {i['category']}** — {i['claim']}")
        out.append(f"  - {i['rationale']}")
        if i.get("suggested_fix"):
            out.append(f"  - _Fix:_ {i['suggested_fix']}")
    return out


def _render_plan(plan: dict, validation: dict | None) -> list[str]:
    out = ["### Experiment plan", "", f"**Research question:** {plan['research_question']}", "",
           "_Hypotheses_", *_render_hypotheses(plan.get("hypotheses", [])),
           "", "_Datasets_", "", *_render_datasets(plan.get("datasets", [])),
           "", "_Workflow_", "", "| # | Agent | Step | Outputs |", "|---|---|---|---|"]
    for s in plan.get("workflow", []):
        out.append(f"| {s['order']} | {s['agent']} | {s['description']} | {', '.join(s.get('outputs', []))} |")
    for field in ("reference_data", "baselines", "metrics", "statistical_tests",
                  "confounders", "stopping_criteria"):
        out += ["", f"_{field.replace('_', ' ').capitalize()}_", *_bullets(plan.get(field, []))]
    if validation is not None:
        out += ["", "**Plan validation (deterministic checks):**", *_render_issues(validation.get("issues", []))]
    return out


def _render_decision(dec: dict) -> list[str]:
    out = ["### Decision", "", f"**Status:** `{dec['status']}`"]
    if dec.get("status_note"):
        out.append(f"  _(coordinator: {dec['status_note']})_")
    out += ["", dec["summary"], "", "_Recommended workflow_", *_bullets(dec.get("recommended_workflow", [])),
            "", f"_Selected hypotheses:_ {', '.join(dec.get('selected_hypotheses', [])) or 'none'}",
            "", f"_Justification evidence:_ {_evidence_counts(dec.get('justification', []))}"]
    if dec.get("disagreements"):
        out += ["", "_Unresolved disagreements_"]
        for d in dec["disagreements"]:
            out.append(f"- **{d['topic']}**")
            out += [f"  - {agent}: {pos}" for agent, pos in d.get("positions", {}).items()]
            if d.get("evidence_needed"):
                out.append(f"  - _Evidence needed:_ {d['evidence_needed']}")
    return out


def render(data: dict) -> str:
    record, ledger = data["lab_record"], data["ledger"]
    entries, llm_calls, tool_calls = ledger["entries"], ledger["llm_calls"], ledger["tool_calls"]
    usage = ledger["usage"]

    # Phase timing: each phase ends at its last entry; the run starts elapsed_s before the last one.
    phase_order: list[str] = []
    phase_end: dict[str, datetime] = {}
    for e in entries:
        key = _phase_key(e["step"])
        if key not in phase_end:
            phase_order.append(key)
        phase_end[key] = max(phase_end.get(key, _ts(e["time"])), _ts(e["time"]))
    run_end = max(phase_end.values()) if phase_end else None
    elapsed = data.get("elapsed_s")
    run_start = run_end - timedelta(seconds=elapsed) if run_end and elapsed else None

    calls_by_phase: dict[str, list[dict]] = defaultdict(list)
    for c in llm_calls:
        calls_by_phase[_phase_key(c["step"])].append(c)
    tools_by_phase = Counter(_phase_key(c.get("step")) for c in tool_calls)

    out = ["# Virtual Lab run report", ""]
    if data.get("case"):
        out.append(f"**Case:** {data['case']}  ")
    out += [f"**Question:** {record['problem']['question'] if record.get('problem') else record['question']}",
            "",
            "| | |", "|---|---|",
            f"| Model | `{record['config'].get('model', '?')}` |",
            f"| Started → finished (UTC) | {run_start:%Y-%m-%d %H:%M:%S} → {run_end:%H:%M:%S} |"
            if run_start else f"| Finished (UTC) | {run_end} |",
            f"| Total time | **{_fmt_s(elapsed)}** |" if elapsed else "| Total time | unknown |",
            f"| Rounds | {record['rounds_run']} (stopped: `{record['termination']}`) |",
            f"| Decision | `{record['decision']['status'] if record.get('decision') else 'none'}` |",
            f"| LLM calls | {usage['llm_calls']} ({usage['lab_llm_calls']} by lab agents) |",
            f"| Tokens in / out | {usage['input_tokens']:,} / {usage['output_tokens']:,} |",
            f"| Tool calls | {usage['tool_calls']} ({usage['blocked_tool_calls']} blocked) |",
            f"| Invalid outputs repaired | {len(record.get('invalid_outputs', []))} |",
            "", "## Timeline", "",
            "| # | Phase | Ends at | Duration | LLM calls | Tokens in / out | Tool calls |",
            "|---|---|---|---|---|---|---|"]
    prev = run_start
    for n, key in enumerate(phase_order, 1):
        end = phase_end[key]
        dur = _fmt_s((end - prev).total_seconds()) if prev else "?"
        calls = calls_by_phase.get(key, [])
        agents = ", ".join(dict.fromkeys(c["agent"] for c in calls))
        tin, tout = sum(c["input_tokens"] for c in calls), sum(c["output_tokens"] for c in calls)
        out.append(f"| {n} | {_phase_title(key)} | {end:%H:%M:%S} | {dur} | {len(calls)} ({agents}) "
                   f"| {tin:,} / {tout:,} | {tools_by_phase.get(key, 0)} |")
        prev = end
    out += ["", "_Durations are wall-clock; calls inside a phase run in parallel unless the lab ran "
            "with `--sequential`._"]

    if any("duration_s" in c for c in llm_calls):
        out += ["", "### Individual LLM calls", "", "| Step | Agent | Started | Duration | Tokens in / out |",
                "|---|---|---|---|---|"]
        for c in llm_calls:
            out.append(f"| {c['step']} | {c['agent']} | {(c.get('start') or '')[11:19]} "
                       f"| {_fmt_s(c.get('duration_s') or 0)} | {c['input_tokens']:,} / {c['output_tokens']:,} |")

    out += ["", "## Step by step", ""]
    current = None
    for e in entries:
        key = _phase_key(e["step"])
        if key != current:
            out += [f"### {_phase_title(key)}", ""]
            current = key
        kind = e["kind"]
        if kind == "problem":
            p = e["problem"]
            area = p.get("study_area") or {}
            period = p.get("time_period") or {}
            out += [f"**Question:** {p['question']}", "",
                    f"**Area:** {area.get('name', '')} {area.get('bbox', '')} · "
                    f"**Period:** {period.get('start', '')} → {period.get('end', '')}", "",
                    "_Objectives_", *_bullets(p.get("objectives", [])), ""]
            extra = {k: v for k, v in p.items()
                     if k not in ("question", "objectives", "study_area", "time_period") and v}
            for field, value in extra.items():
                if isinstance(value, list):
                    out += [f"_{field.replace('_', ' ').capitalize()}_", *_bullets(value), ""]
                else:
                    out += [f"_{field.replace('_', ' ').capitalize()}:_ {value}", ""]
        elif kind in ("proposal", "revision"):
            label = "Proposal" if kind == "proposal" else f"Revision {e['proposal'].get('revision', '')}"
            out += [f"#### {label} — `{e['agent']}`", "", *_render_proposal(e["proposal"]), ""]
        elif kind == "validation":
            c = e["critique"]
            out += [f"<details><summary>Validator findings on <code>{c['target']}</code> "
                    f"({len(c.get('issues', []))} issues)</summary>", "",
                    *_render_issues(c.get("issues", [])), "", "</details>", ""]
        elif kind == "critique":
            c = e["critique"]
            out += [f"#### `{c['author']}` → `{c['target']}`", "", *_render_issues(c.get("issues", [])), ""]
        elif kind == "literature":
            c = e["check"]
            out += [f"#### Literature check `{c['claim_id']}` — **{c['verdict']}** ({c['scope']})", "",
                    f"**Contested claim** (`{c['raised_by']}` → `{c.get('target') or 'all'}`): {c['claim']}"]
            if c.get("objection"):
                out.append(f"  \n**Objection:** {c['objection']}")
            if c.get("queries"):
                out += ["", "_arXiv queries:_ " + "; ".join(f"`{q}`" for q in c["queries"])]
            if c.get("papers"):
                out += ["", "| arXiv | Title | Year | Citations |", "|---|---|---|---|"]
                out += [f"| [{p['arxiv_id']}](https://arxiv.org/abs/{p['arxiv_id']}) | {p.get('title', '')} "
                        f"| {p.get('year') or ''} | {p['citation_count'] if p.get('citation_count') is not None else '?'} |"
                        for p in c["papers"]]
            out += ["", f"**Reviewer:** {c.get('summary', '')}", ""]
        elif kind == "plan":
            out += [*_render_plan(e["plan"], e.get("validation")), ""]
        elif kind == "decision":
            out += [*_render_decision(e["decision"]), ""]
            if e.get("termination"):
                out += [f"_Termination:_ `{e['termination']}`", ""]

    out += ["## Grounding tool calls", ""]
    if not tool_calls:
        out.append("_No tool calls were made: every claim is the model's own knowledge._")
    else:
        out += ["| Id | Step | Agent | Tool | Status | Args |", "|---|---|---|---|---|---|"]
        for c in tool_calls:
            args = json.dumps(c.get("args", {}), default=str)[:120].replace("|", "\\|")
            via = f" (via {c['via']})" if c.get("via") else ""
            out.append(f"| {c['id']} | {c.get('step')} | {c.get('agent')}{via} | {c['tool']} "
                       f"| {c['status']} | `{args}` |")

    if record.get("invalid_outputs"):
        out += ["", "## Invalid outputs", ""]
        out += [f"- {json.dumps(i, default=str)[:300]}" for i in record["invalid_outputs"]]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_json", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output .md path (default: next to the input, same name).")
    args = parser.parse_args()

    data = json.loads(args.result_json.read_text())
    out_path = args.output or args.result_json.with_suffix(".md")
    out_path.write_text(render(data))
    print(out_path)


if __name__ == "__main__":
    main()
