"""Completion times: log parsing, answer matching and queued-API exclusions."""
import logging
from pathlib import Path
import tempfile
import unittest

from agenticeoecosystem.utils.logging import _FILE_FMT
from scripts.reporting import completion_times as timing


class CompletionTimeTests(unittest.TestCase):
    def write_log(self, folder: Path, messages: list[str]) -> Path:
        """Write messages with the formatter that real generation logs use."""
        path = folder / "generate.log"
        path.write_text("\n".join(
            _FILE_FMT.format(logging.LogRecord("runner", logging.INFO, "", 0, message, None, None))
            for message in messages), encoding="utf-8")
        return path

    def test_failed_attempt_is_not_timed_and_retry_is_matched_by_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            log = self.write_log(Path(folder), [
                "Rebuilding agents — pipeline=multi  model=eve  provider=eve  temperature=0.0",
                "[1/3] Task TASK_a: first", "  → Done in 9.0s — 1 step(s)  tokens: 10 in / 2 out\n1. x()",
                "[2/3] Task TASK_b: failed", "  → ERROR on task TASK_b: timeout",
                "[3/3] Task TASK_a: retry",
                "  → Done in 4.5s — 1 step(s)  tokens: 11 in / 3 out  cost: $0.0100 (running total: $0.01)\n1. x()"])
            self.assertEqual(timing.read_durations([log]),
                             {("eve", "multi", "TASK_a", 10, 2): 9.0,
                              ("eve", "multi", "TASK_a", 11, 3): 4.5})

    def test_every_untimed_task_keeps_its_reason(self) -> None:
        def task(name: str, tool: str) -> dict:
            return {"task_ID": name, "generated_solution": {"steps": [{"function_name": tool}]},
                    "generated_solution_input_tokens": 1, "generated_solution_output_tokens": 1}

        results = {"metadata": {"model": "eve", "pipeline": "single"},
                   "tasks": [task("a", "buffer"), task("b", "fetch_era5_land"), task("c", "buffer"),
                             task("e", "buffer")]}
        rows = timing.collect("m", results, set("abcde"), {"c"}, {"fetch_era5_land"}, {
            ("eve", "single", "a", 1, 1): 6.0,
            ("eve", "multi", "e", 1, 1): 7.0})  # Same answer in another pipeline must not count.
        self.assertEqual([row["status"] for row in rows],
                         ["timed", "excluded_called", "excluded_reference", "no_answer", "no_log"])
        self.assertEqual(timing.summarise(rows)["median"], 6.0)

    def test_local_climate_tools_are_not_treated_as_queued(self) -> None:
        tools = timing.queued_tools({"tools": {
            "fetch_era5_land": {"agents": ["climate_agent"]},
            "convert_units": {"agents": ["climate_agent"]},
            "search_eumetsat_products": {"agents": ["eumetsat_agent"]}}})
        self.assertEqual(tools, {"fetch_era5_land", "search_eumetsat_products"})


if __name__ == "__main__":
    unittest.main()
