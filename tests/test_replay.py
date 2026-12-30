"""Check session integrity, business outputs and explicit failures independently."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from threading import Event
from unittest.mock import patch

from ark_evidence.corpus.build import CHUNKS
from ark_evidence.lookup import replay, runtime


class ReplaySafety(unittest.TestCase):
    def test_exhausted_workers_do_not_queue_more_hung_calls(self):
        stalled = Event()
        released = Event()
        pool = runtime.SLOTS

        def block():
            try:
                stalled.wait(2)
                return {"action": "refuse"}
            finally:
                released.set()

        # Leave one slot free for a sleeping worker, and restore the pool even on failure.
        occupied = 0
        try:
            for _ in range(3):
                self.assertTrue(pool.acquire(timeout=2))
                occupied += 1
            self.assertTrue(pool.acquire(timeout=2))
            pool.release()
            try:
                self.assertEqual(runtime.bounded(block, 0.02), ("timeout", None))
                self.assertEqual(runtime.bounded(block, 0.02), ("busy", None))
            finally:
                stalled.set()
                self.assertTrue(released.wait(1))
                self.assertTrue(pool.acquire(timeout=1))
                pool.release()
        finally:
            for _ in range(occupied):
                pool.release()
        self.assertEqual(runtime.bounded(lambda: {"action": "refuse"}, 1)[0], "ok")

    def test_empty_or_invalid_tool_output_is_a_failure(self):
        for data in (None, {}, {"action": "answer", "claims": [], "evidence": []}):
            with self.subTest(data=data):
                self.assertEqual(runtime.bounded(lambda data=data: data, 1), ("error", None))

    def test_scenarios_are_independent_and_distinct(self):
        rows = list(replay.scenarios())
        self.assertEqual(len({row[0] for row in rows}), len(rows))
        self.assertEqual(len({row[2][0] for row in rows}), len(rows))
        self.assertGreaterEqual(sum(row[1] == "normal" for row in rows), 20)
        self.assertGreaterEqual(len(replay.MULTI), 4)
        for _, _, prompts, _, counts, _ in rows:
            self.assertEqual(len(prompts), len(counts) + 1)


@unittest.skipUnless(CHUNKS.is_file() and find_spec("numpy"), "requires local corpus and numpy")
class ReplayReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(
            runtime, "local_model", side_effect=AssertionError("unexpected MLX load")
        ):
            cls.report = replay.run()
        cls.cases = {row["id"]: row for row in cls.report["sessions"]}

    def test_all_checks_include_business_results(self):
        self.assertEqual(self.report["verification"], "fixed_score_1")
        bad = {r["id"]: r["errors"] for r in self.cases.values() if not r["passed"]}
        self.assertFalse(bad, bad)
        self.assertEqual(self.report["checks"]["passed"], len(self.cases))
        self.assertEqual(self.report["checks"]["failed_ids"], [])

    def test_detects_wrong_answer_even_if_execution_succeeds(self):
        sample = self.cases["P01"]
        answer = deepcopy(sample["turns"][0])
        answer["default"] = "100"
        answer["evidence"][0]["quote"] += " altered"
        errors = replay.check(answer, sample["expected"], 1, None, None)
        self.assertIn("default mismatch", errors)
        self.assertIn("Source or link mismatch", errors)

    def test_totals_count_every_question_and_injected_failure(self):
        total, groups = self.report["summary"], self.report["groups"]
        num_questions = sum(len(row[2]) for row in replay.scenarios())
        for key in ("questions", "sessions", "users", "success", "calls", "fallbacks"):
            self.assertEqual(total[key], sum(g[key] for g in groups.values()))
        self.assertEqual(total["users"], len(self.cases))
        self.assertEqual(total["questions"], num_questions)
        self.assertEqual(total["calls"], num_questions)
        self.assertEqual(total["sessions"], len(self.cases))
        self.assertAlmostEqual(total["questions_per_user"], num_questions / len(self.cases))
        self.assertAlmostEqual(
            total["success_rate"], (num_questions - len(replay.FAULTS)) / num_questions
        )
        self.assertEqual(groups["fault"]["statuses"], {"timeout": 1, "error": 2})
        self.assertEqual(groups["fault"]["fallbacks"], 3)
        self.assertEqual(groups["fault"]["success"], 0)

    def test_delayed_call_returns_early_and_double_failure_returns_refusal(self):
        delay, exception, double = [self.cases[k]["turns"][0] for k in ("F01", "F02", "F03")]
        self.assertLess(delay["trace"]["ms"], self.report["injected_delay_ms"])
        for row in (delay, exception):
            self.assertEqual(row["action"], "search")
            self.assertTrue(row["evidence"])
            self.assertFalse(row["claims"])
        self.assertEqual(double["action"], "refuse")
        self.assertFalse(double["evidence"])

    def test_invalid_choice_preserves_original_options_and_counter(self):
        turns = self.cases["M07"]["turns"]
        self.assertEqual([t["turn"] for t in turns], [1, 2, 3])
        self.assertEqual(turns[0]["choices"], turns[1]["choices"])
        self.assertIn("\u6c38\u4e45\u914d\u7f6e", turns[2]["section"])
        self.assertFalse(any("session" in t for t in turns))

    def test_interleaved_users_do_not_share_choices_or_reuse_old_tokens(self):
        def ask(question, session=None):
            return runtime.turn(
                question, session=session, scorer=lambda q, r: 1, qa_fn=replay.broken, log=None
            )

        with patch.object(runtime, "PENDING", {}):
            first = ask("\u91c7\u6837\u53c2\u6570\u600e\u4e48\u914d\uff1f")["session"]
            second = ask("\u60e9\u7f5a\u7cfb\u6570\u600e\u4e48\u8bbe\uff1f")["session"]
            self.assertNotEqual(first, second)
            self.assertEqual(ask("1", second)["parameter"], "frequency_penalty")
            self.assertEqual(ask("1", first)["parameter"], "temperature")
            self.assertEqual(ask("stream \u600e\u4e48\u8bbe\uff1f", first)["turn"], 1)
            self.assertFalse(runtime.PENDING)
