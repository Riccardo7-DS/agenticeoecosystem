"""A judge that changes between candidates, hours or hosts must stop the scoring."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agenticeoecosystem.config import credentials
from agenticeoecosystem.evaluation import judge_consistency as consistency

ROOT = Path(__file__).resolve().parents[1]
NORMAL = [True, True, False] * 14  # A normal judge withholds two thirds here.


class JudgeConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, name: str, withheld: list[bool], hour: int | None = None, host: str | None = None,
             truncated: bool = True, judge: str = "deepseek") -> Path:
        tasks = []
        for number, missing in enumerate(withheld):
            result = {"criteria": [{"score": 2}, {"score": None if missing else 1}, {"score": 2}]}
            if hour is not None:
                result["judge_calls"] = [{"at": f"2026-10-08T{hour:02}:10:00+00:00", "host": host}]
            tasks.append({"task_ID": f"T{number}", "generated_solution": {"final_answer": "Answer"},
                          "evaluator_evidence": {"v1.rubric": {"truncated": truncated},
                                                 "v1.protocol": {"phase_results": {"rubric": result}}}})
        path = self.root / f"results_{name}_v1.json"
        path.write_text(json.dumps({"tasks": tasks, "metadata": {"unified_evaluation": {
            "model": judge, "source": f"/data/results_{name}.json"}}}))
        return path

    def changed(self, report: dict, judge: str = "deepseek") -> set[tuple[str, str]]:
        return {(g["kind"], g["name"]) for g in report["judges"][judge]["groups"] if g["changed"]}

    def test_the_october_pattern_is_caught(self) -> None:
        paths = [self.save("A", NORMAL, 9), self.save("B", NORMAL, 10),
                 self.save("lenient", [False] * 40 + [True], 19)]
        with self.assertRaisesRegex(consistency.JudgeBehaviourChanged, "results_lenient, cut off evidence: 1 of 41"):
            consistency.require_consistent_judges(paths)
        self.assertEqual(self.changed(consistency.check_judge_consistency(paths)),
                         {("candidate", "results_lenient"), ("hour", "2026-10-08 19:00 UTC")})

    def test_a_change_during_one_candidate_or_by_host_is_caught(self) -> None:
        paths = [self.save("A", NORMAL, 9, "HostA"), self.save("B", NORMAL[:20], 10, "HostA")]
        mixed = json.loads(paths[1].read_text())
        extra = json.loads(self.save("C", [False] * 30, 11, "HostB").read_text())
        mixed["tasks"] += extra["tasks"]
        paths[1].write_text(json.dumps(mixed))
        self.assertLessEqual({("hour", "2026-10-08 11:00 UTC"), ("host", "HostB")},
                             self.changed(consistency.check_judge_consistency(paths)))

    def test_ordinary_variation_passes(self) -> None:
        paths = [self.save("A", NORMAL, 9), self.save("B", [True, False] * 20, 10)]
        self.assertEqual(consistency.require_consistent_judges(paths)["status"], "consistent")

    def test_only_the_last_score_of_an_answer_counts(self) -> None:
        paths = [self.save("A", NORMAL, 9), self.save("B", NORMAL, 10), self.save("C", [False] * 42, 19)]
        repaired = json.loads(paths[2].read_text())
        repaired["tasks"] = json.loads(self.save("again", NORMAL, 21).read_text())["tasks"]
        again = self.root / "results_C_again.json"
        again.write_text(json.dumps(repaired))
        report = consistency.check_judge_consistency([again, *paths])
        self.assertEqual((report["status"], report["judges"]["deepseek"]["answers"]), ("consistent", 126))

    def test_other_files_in_a_folder_are_listed_and_skipped(self) -> None:
        other = self.root / "results_input.json"
        other.write_text('{"metadata": {}, "tasks": []}')
        report = consistency.check_judge_consistency([other, self.save("A", NORMAL, 9), self.save("B", NORMAL, 10)])
        self.assertEqual((report["status"], report["skipped_files"]), ("consistent", [str(other)]))

    def test_scores_withheld_by_the_code_are_ignored(self) -> None:
        path = self.save("none", [True] * 40, 9, truncated=False)
        saved = json.loads(path.read_text())
        for task in saved["tasks"]:
            task["evaluator_evidence"]["v1.rubric"]["available"] = False
        path.write_text(json.dumps(saved))
        self.assertEqual(consistency.read_rubric_calls(path), [])

    def test_judges_are_compared_only_with_themselves(self) -> None:
        report = consistency.check_judge_consistency(
            [self.save("A", NORMAL, 9), self.save("B", [False] * 40, 9, judge="luna")])
        self.assertEqual(report["status"], "not_checked")

    def test_a_reviewed_difference_passes_until_the_scores_change(self) -> None:
        paths = [self.save("A", NORMAL, 9), self.save("B", NORMAL, 10), self.save("C", [False] * 41)]
        entry = {"judge": "deepseek", "kind": "candidate", "name": "results_C", "evidence": "cut off",
                 "answers": 41, "withheld": 0}
        self.assertEqual(consistency.check_judge_consistency(paths, [entry])["status"], "changed")
        entry["reason"] = "Its answers cite their sources"
        report = consistency.require_consistent_judges(paths, [entry])
        self.assertIn("reviewed and accepted", consistency.describe(report))
        self.save("C", [False] * 40 + [True])
        with self.assertRaises(consistency.JudgeBehaviourChanged):
            consistency.require_consistent_judges(paths, [entry])

    def test_complete_evidence_is_compared_separately_and_missing_answers_ignored(self) -> None:
        empty = self.save("empty", [False] * 40, 9)
        saved = json.loads(empty.read_text())
        for task in saved["tasks"]:
            task["generated_solution"] = None
        empty.write_text(json.dumps(saved))
        full = self.save("full", [False] * 40, 9, truncated=False)
        report = consistency.check_judge_consistency([full, empty, self.save("A", NORMAL, 9)])
        self.assertEqual((report["status"], report["judges"]["deepseek"]["answers"]), ("not_checked", 82))
        report = consistency.check_judge_consistency([full, self.save("B", NORMAL, 10, truncated=False)])
        self.assertEqual(report["status"], "changed")

    def test_times_come_from_the_log_of_older_runs(self) -> None:
        path = self.save("Old", [False])
        (self.root / "judging.log").write_text(
            "2026-10-08 19:19:28,948 INFO agenticeoecosystem.evaluation.runners.full_evaluation "
            "results_Old.json T0: rubric\n")
        self.assertEqual(consistency.read_rubric_calls(path)[0].judged_at.isoformat(),
                         "2026-10-08T19:19:28+00:00")

    def test_script_exit_codes(self) -> None:
        def run(*names: Path) -> int:
            return subprocess.run([sys.executable, ROOT / "scripts/judging/check_judge_consistency.py", *names],
                                  capture_output=True, timeout=120).returncode
        a, b = self.save("A", NORMAL, 9), self.save("B", NORMAL, 10)
        self.assertEqual([run(a, b), run(a)], [0, 2])
        self.save("lenient", [False] * 40, 19)
        self.assertEqual(run(self.root), 1)


class RecordedCallsTests(unittest.TestCase):
    def client(self, sent: list) -> SimpleNamespace:
        def create(**kwargs: object) -> SimpleNamespace:
            sent.append(kwargs)
            return SimpleNamespace(model="m", provider="HostA",
                                   choices=[SimpleNamespace(finish_reason="stop")])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def test_calls_are_recorded_and_the_host_is_fixed(self) -> None:
        sent: list = []
        with patch.object(credentials, "_build_openai_client", side_effect=lambda *_: self.client(sent)):
            with credentials.record_client_calls("deepinfra") as calls:
                credentials.get_openai_client("openrouter").chat.completions.create(model="m")
                credentials.get_openai_client("vllm").chat.completions.create(model="m")
            credentials.get_openai_client("openrouter").chat.completions.create(model="m")
        self.assertEqual([(c["host"], c["model"], c["finish_reason"]) for c in calls], [("HostA", "m", "stop")] * 2)
        self.assertEqual([k.get("extra_body") for k in sent],
                         [{"provider": {"only": ["deepinfra"], "allow_fallbacks": False}}, None, None])

    def test_the_real_client_can_be_wrapped(self) -> None:
        with credentials.record_client_calls():
            client = credentials.get_openai_client("vllm")
            self.assertEqual(client.chat.completions.create.__name__, "recorded_create")


if __name__ == "__main__":
    unittest.main()
