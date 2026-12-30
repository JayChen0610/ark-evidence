"""Verify frozen outputs without starting a model or requiring network access."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ark_evidence.corpus.build import CHUNKS
from ark_evidence.lookup.experiment import OUT, questions
from ark_evidence.lookup.measure import grade_rows, load, metrics
from ark_evidence.lookup.quality import gate, settings
from ark_evidence.lookup.runtime import statistics, turn


class EvaluationTests(unittest.TestCase):
    def test_credential_screening_precedes_inference_and_logging(self):
        token = "sk-" + "x" * 40
        with TemporaryDirectory() as tmp, patch("ark_evidence.lookup.runtime.local_model") as model:
            log = Path(tmp) / "log"
            r = turn("\u5bc6\u94a5\u4e3a " + token, log=log)
            self.assertEqual(r["reason"], "credential")
            model.assert_not_called()
            self.assertNotIn(token, log.read_text())
            self.assertNotIn("\u5bc6\u94a5", log.read_text())
            self.assertIsNone(statistics([json.loads(log.read_text())])["success_rate"])

    def test_threshold_hides_unsupported_claims_and_options(self):
        raw = dict(
            action="answer",
            route="directory",
            confidence=0.59,
            url="invisible",
            evidence=[{}],
            claims=[{"text": "unverified"}],
            choices=[{"id": "bad"}],
        )
        r = gate(raw, 0.96, 0.5)
        self.assertEqual(r["action"], "refuse")
        self.assertFalse(r["claims"] or r["evidence"])
        self.assertNotIn("url", r)
        self.assertNotIn("choices", r)
        self.assertEqual(gate(dict(raw, route="parameter"), 0.96, 0.5)["action"], "answer")

    def test_conservative_counters(self):
        data = [
            ({"expected": exp, "gold": []}, dict(action=act, claims=[], evidence=[]), {}, False)
            for exp, act in [("answer", "clarify"), ("refuse", "answer"), ("refuse", "clarify")]
        ]
        m = metrics(list(grade_rows(data, 0.96)))
        self.assertEqual(m["uncovered_refusal"], 0)
        self.assertEqual(m["false_refusal"], 1)
        self.assertEqual(m["wrong"], 1)
        self.assertEqual(m["support"], 0)
        self.assertIsNone(metrics(list(grade_rows(data[::2], 0.96)))["support"])

    def test_answerable_and_unanswerable_splits(self):
        seen = set()
        for split in ["dev", "test", "blind", "acceptance"]:
            batch = questions(split)
            self.assertEqual(len(batch), 48)
            for q in batch:
                self.assertEqual(bool(q["gold"]), q["expected"] == "answer")
                self.assertNotIn(q["question"], seen)
                seen.add(q["question"])
            for route in ("qa", "directory", "parameter"):
                for action in ("answer", "refuse"):
                    self.assertEqual(
                        sum(r["expected"] == action and r["route"] == route for r in batch), 8
                    )

    def test_blind_review_has_no_human_decisions(self):
        queue = json.loads((OUT / "review-sample.json").read_text())
        self.assertEqual(len({r["id"] for r in queue}), 36)
        self.assertEqual(sum(r["id"].startswith("V") for r in queue), 24)
        self.assertFalse(any("human" in row for row in queue))

    @unittest.skipUnless(CHUNKS.exists(), "requires the snapshot")
    def test_final_metrics_and_citations_recompute(self):
        summary = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(settings(), summary["policy"])
        sets = []
        for split in ("dev", "test", "blind", "acceptance"):
            data = load(split + "-A-3-final", 0.96)
            sets.append(list(grade_rows(data, 0.96, 0.5)))
            self.assertTrue(all(r["intact"] for r in sets[-1] if r["result"]["action"] == "answer"))
        self.assertEqual(metrics(sets[-1]), summary["stages"]["V retest"])
        self.assertEqual(metrics(sum(sets[:3], [])), summary["stages"]["Regression after fixes"])

    @unittest.skipUnless(CHUNKS.exists(), "requires the snapshot")
    def test_regressions_unknown_child_and_operation(self):
        from ark_evidence.lookup.catalog import lookup

        for question, kind in [
            (
                "\u8054\u7f51\u641c\u7d22\u7684 web_search_options.unknown_filter \u53c2\u6570\u600e\u4e48\u8bbe\uff1f",
                "parameter",
            ),
            (
                "API Key \u7684\u8c03\u7528\u767d\u540d\u5355\u540c\u6b65\u5230\u5176\u4ed6\u8d26\u53f7\u5728\u54ea\u914d\uff1f",
                "directory",
            ),
        ]:
            self.assertEqual(lookup(question, kind)["action"], "refuse")
        self.assertIn(
            "\u5220\u9664",
            lookup(
                "\u60f3\u79fb\u9664\u4e0d\u518d\u4f7f\u7528\u7684 API Key\uff0c\u6587\u6863\u5728\u54ea\uff1f",
                "directory",
            )["section"],
        )
