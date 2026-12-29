"""Stop a judge whose behaviour changed from reaching the final scores.

A hosted judge can change without notice: another host or version can answer behind
the same model name. On 8 October 2026 the DeepSeek judge almost stopped answering
"cannot verify" for five hours, which raised the rubric scores of three candidates.

A withheld rubric score counts as zero, so its frequency directly moves the results.
`check_judge_consistency` compares that frequency between candidates, hours and hosts
of the same judge. It looks only at answers whose evidence was cut off at the prompt
limit, because the frequency otherwise depends on how much evidence a candidate has.
A flagged group needs a human decision: candidates can also really differ.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MIN_ANSWERS = 8          # Smaller groups cannot show a clear difference.
MIN_DIFFERENCE = 0.25    # Ignore differences too small to matter for the scores.
FAMILY_ALPHA = 0.001     # Chance of any false alarm per judge, over all its groups.

_LOG_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO \S+ (\S+\.json) (\S+): rubric$")


class JudgeBehaviourChanged(RuntimeError):
    """Raised when a judge's scores must not be used before someone has checked them."""


@dataclass(frozen=True)
class RubricCall:
    """One rubric score of one answer by one judge."""

    judge: str
    candidate: str
    task_id: str
    withheld: bool
    judged_at: datetime | None
    host: str | None


def _logged_times(folder: Path) -> dict[tuple[str, str], datetime]:
    """Read rubric start times from judging.log, for files saved before calls were recorded."""
    log = folder / "judging.log"
    times = {}
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if match := _LOG_LINE.match(line):
                stamp = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc)
                times[match[2], match[3]] = stamp  # A resumed task keeps its last attempt.
    return times


def read_rubric_calls(path: Path) -> list[RubricCall]:
    """Return the judged rubric answers with cut-off evidence from one evaluation file."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    metadata = saved["metadata"]["unified_evaluation"]
    source = Path(metadata["source"]).name
    logged = _logged_times(path.parent)
    calls = []
    for task in saved["tasks"]:
        evidence = task.get("evaluator_evidence") or {}
        for key, protocol in evidence.items():
            if not key.endswith(".protocol"):
                continue
            result = protocol.get("phase_results", {}).get("rubric", {})
            context = evidence.get(key.removesuffix(".protocol") + ".rubric") or {}
            answer = ((task.get("generated_solution") or {}).get("final_answer") or "").strip()
            if not answer or not context.get("truncated") or not result.get("criteria"):
                continue
            # The last call produced the saved score; earlier ones were retries.
            last = (result.get("judge_calls") or [{}])[-1]
            at = datetime.fromisoformat(last["at"]) if last.get("at") else logged.get((source, task["task_ID"]))
            calls.append(RubricCall(
                judge=metadata["model"], candidate=Path(source).stem, task_id=task["task_ID"],
                withheld=any(c.get("score") is None for c in result["criteria"]),
                judged_at=at, host=last.get("host")))
    return calls


def _fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided Fisher exact p-value for a of n against b of m."""
    total, hits = n + m, a + b
    weights = {k: math.comb(n, k) * math.comb(m, hits - k)
               for k in range(max(0, hits - m), min(n, hits) + 1)}
    return sum(w for w in weights.values() if w <= weights[a]) / math.comb(total, hits)


def _groups(calls: list[RubricCall]) -> dict[tuple[str, str], list[RubricCall]]:
    groups: dict[tuple[str, str], list[RubricCall]] = {}
    for call in calls:
        groups.setdefault(("candidate", call.candidate), []).append(call)
        if call.judged_at:
            hour = call.judged_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
            groups.setdefault(("hour", hour), []).append(call)
        if call.host:
            groups.setdefault(("host", call.host), []).append(call)
    return groups


def check_judge_consistency(paths: Iterable[Path]) -> dict[str, Any]:
    """Compare each candidate, hour and host with the judge's other answers.

    status is "changed" if any group stands out, "not_checked" if a judge has too few
    answers to compare, and "consistent" otherwise.
    """
    by_judge: dict[str, list[RubricCall]] = {}
    for path in paths:
        for call in read_rubric_calls(Path(path)):
            by_judge.setdefault(call.judge, []).append(call)
    judges = {}
    for judge, calls in sorted(by_judge.items()):
        tests = []
        for (kind, name), group in sorted(_groups(calls).items()):
            rest = len(calls) - len(group)
            if len(group) < MIN_ANSWERS or rest < MIN_ANSWERS:
                continue
            withheld = sum(c.withheld for c in group)
            others = sum(c.withheld for c in calls) - withheld
            tests.append({"kind": kind, "name": name, "answers": len(group), "withheld": withheld,
                          "share": withheld / len(group), "share_elsewhere": others / rest,
                          "p_value": _fisher(withheld, len(group), others, rest)})
        for test in tests:
            test["changed"] = (test["p_value"] < FAMILY_ALPHA / len(tests)
                               and abs(test["share"] - test["share_elsewhere"]) >= MIN_DIFFERENCE)
        judges[judge] = {
            "status": ("changed" if any(t["changed"] for t in tests)
                       else "consistent" if tests else "not_checked"),
            "answers": len(calls), "without_time": sum(c.judged_at is None for c in calls),
            "hosts": sorted({c.host for c in calls if c.host}), "groups": tests}
    statuses = {judge["status"] for judge in judges.values()}
    status = next((s for s in ("changed", "not_checked") if s in statuses), "consistent")
    return {"status": status if judges else "not_checked", "judges": judges}


def describe(report: dict[str, Any]) -> str:
    """Summarise a report for a log or terminal."""
    lines = []
    for judge, result in report["judges"].items():
        lines.append(f"{judge}: {result['status']} ({result['answers']} answers with cut-off evidence)")
        lines += [f"  {t['kind']} {t['name']}: {t['withheld']} of {t['answers']} withheld ({t['share']:.0%}), "
                  f"{t['share_elsewhere']:.0%} elsewhere, p={t['p_value']:.1g}"
                  for t in result["groups"] if t["changed"]]
        if len(result["hosts"]) > 1:
            lines.append(f"  answered by several hosts: {', '.join(result['hosts'])}")
        if result["without_time"]:
            lines.append(f"  {result['without_time']} answers have no recorded time")
    return "\n".join(lines) or "No rubric answers with cut-off evidence found"


def require_consistent_judges(paths: Iterable[Path]) -> dict[str, Any]:
    """Return the report, or raise if a judge changed. Call this before combining scores."""
    report = check_judge_consistency(paths)
    if report["status"] == "changed":
        raise JudgeBehaviourChanged(
            "A judge's behaviour changed. Check the groups below, and judge them again if the "
            "judge is the cause, before using these scores.\n" + describe(report))
    return report
