"""Offline tests for the workspace and committed experiment data."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from ark_evidence.paths import BENCHMARKS, DATA, RESULTS
from ark_evidence.qa.citation_report import draft_signature
from ark_evidence.qa.configuration import GUIDE_SHA256
from ark_evidence.retrieval.metrics import CONFIG, load_questions
from ark_evidence.web.__main__ import ROUTES, process_request


def read_json(file: Path):
    return json.loads(file.read_text(encoding="utf-8"))


class WorkspaceTests(unittest.TestCase):
    def test_static_routes(self):
        for route, (file, mime) in ROUTES.items():
            with self.subTest(route=route):
                self.assertGreater(file.stat().st_size, 0)
                if mime == "text/html":
                    html = file.read_text(encoding="utf-8")
                    self.assertIn("Ark Evidence", html)
                    self.assertNotIn("@@CARDS@@", html)
                    self.assertNotIn("<!-- content -->", html)

    @patch("ark_evidence.web.__main__.load_pipeline")
    def test_local_actions_skip_model(self, pipeline):
        self.assertEqual(
            process_request({"question": "I received HTTP 401. What should I do?"})["action"],
            "clarify",
        )
        self.assertEqual(process_request({"tool": "preview"})["action"], "clarify")
        with self.assertRaises(ValueError):
            process_request({"tool": "unknown"})
        pipeline.assert_not_called()

    def test_pinned_configuration_guide(self):
        snapshot = read_json(DATA / "snapshot.json")
        self.assertEqual(snapshot["fingerprint"], CONFIG["corpus"])
        guide = next(
            entry
            for entry in snapshot["sources"]
            if entry["doc_id"] == "environment-variable-configuration-guide"
        )
        self.assertEqual(guide["sha256"], GUIDE_SHA256)

    def test_archived_draft_identity(self):
        run = read_json(RESULTS / "answers.json")
        questions = load_questions("test") + read_json(BENCHMARKS / "boundary.json")
        reviews = read_json(BENCHMARKS / "review.json")
        self.assertEqual(run["qrels"], CONFIG["test_sha256"])
        self.assertEqual(run["corpus"], CONFIG["corpus"])
        for draft, question in zip(run["trials"], questions, strict=True):
            self.assertEqual(draft["question"], question["question"])
            self.assertEqual(draft["id"], question["id"])
            self.assertEqual(
                draft_signature(draft),
                reviews[draft["id"]]["signature"],
                "Review the changed draft before publishing.",
            )
            for item in draft["evidence"]:
                self.assertIn(item["chunk_id"], draft["candidates"])
                self.assertTrue(item["url"].startswith("https://docs.volcengine.com/"))
