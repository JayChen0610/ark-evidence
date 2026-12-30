"""No model weights required. Unit tests plus audits of archived run data."""

import importlib.util
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ark_evidence.retrieval.metrics import (
    CONFIG,
    RESULTS,
    encoder_result_path,
    load_questions,
    load_verified_corpus,
    score_ranking,
    select_encoder,
    summarize_trials,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class ExperimentTests(unittest.TestCase):
    def test_equivalence_duplicates_and_cutoff(self):
        question = dict(expected=[dict(any_of=["a", "a2"]), dict(any_of=["b"])])
        result = score_ranking(question, ["x", "a2", "a", "b"])
        self.assertEqual(
            (result["recall3"], result["hit3"], result["full3"], result["mrr3"]), (0.5, 1, 0, 0.5)
        )
        self.assertEqual(score_ranking(question, ["x", "y", "z", "b"])["hit3"], 0)
        self.assertEqual(score_ranking(question, ["a", "b"])["recall3"], 1)

    def test_one_chunk_can_support_two_points(self):
        question = dict(expected=[dict(any_of=["a", "z"]), dict(any_of=["b", "z"])])
        self.assertTrue(score_ranking(question, ["z"])["full3"])

    def test_frozen_sets(self):
        a, b = load_questions("selection"), load_questions("test")

        def evidence_ids(questions):
            return {
                chunk
                for question in questions
                for group in question["expected"]
                for chunk in group["any_of"]
            }

        self.assertFalse(evidence_ids(a) & evidence_ids(b))
        self.assertEqual(len({question["question"] for question in a + b}), 48)
        self.assertEqual(sum(len(question["expected"]) for question in b), 40)

    def test_selection_tie_break(self):
        def report(x):
            return dict(device="cpu", summary=dict(recall3=0.75, hit3=1, mrr3=0.5, mean_ms=x))

        self.assertEqual(select_encoder([report(30), report(12)])["summary"]["mean_ms"], 12)

    @unittest.skipUnless(HAS_NUMPY, "BM25 tests require numpy")
    def test_lexical(self):
        from ark_evidence.retrieval.lexical import (
            BM25,
            reciprocal_rank_fusion,
            tokenize,
        )

        self.assertIn("\u4f1a\u8bdd", list(tokenize("\u4f1a\u8bdd\u8c03\u7528")))
        self.assertIn("tool_call_id", list(tokenize("tool_call_id")))
        self.assertIn("too", list(tokenize("RequestBurstTooFast")))
        self.assertEqual(
            BM25(["\u4e24\u4e2a\u9519\u8bef", "\u547d\u4e2d\u8bcd test_token"]).rank("TEST_TOKEN")[
                0
            ],
            [1],
        )
        order, scores = reciprocal_rank_fusion([4, 5, 6], [5, 3])
        self.assertEqual(order[0], 5)
        self.assertEqual(len(order), 4)
        self.assertAlmostEqual(scores[5], 1 / 61 + 1 / 62)


@unittest.skipUnless((RESULTS / "retrieval.json").exists(), "run experiments first")
class ResultAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.strategy = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
        cls.selection = [
            json.loads((encoder_result_path(i)).read_text(encoding="utf-8"))
            for i in range(len(CONFIG["models"]))
        ]

    def verify_trials(self, trials, summary, qrels):
        self.assertEqual([trial["id"] for trial in trials], [question["id"] for question in qrels])
        for row, question in zip(trials, qrels, strict=True):
            self.assertEqual(len(row["times_ms"]), CONFIG["repeats"])
            self.assertTrue(all(t > 0 and math.isfinite(t) for t in row["times_ms"]))
            self.assertEqual(len(set(row["ranking"])), len(row["ranking"]))
            self.assertEqual(len(row["ranking"]), len(row["scores"]))
            self.assertTrue(all(math.isfinite(s) for s in row["scores"]))
            self.assertEqual(row["scores"], sorted(row["scores"], reverse=True))
            # Independent evidence-set intersection, including alternative citations.
            hits = set(row["ranking"][:3])
            points = [bool(hits.intersection(g["any_of"])) for g in question["expected"]]
            self.assertEqual(sum(points) / len(points), row["recall3"])
            self.assertEqual(int(any(points)), row["hit3"])
            self.assertEqual(int(all(points)), row["full3"])
            self.assertEqual(score_ranking(question, row["ranking"])["ranks"], row["ranks"])
        self.assertEqual(summary, summarize_trials(trials))

    def test_model_comparison(self):
        for trial, repo in zip(self.selection, CONFIG["models"], strict=True):
            self.assertEqual(trial["repo"], repo)
            self.assertEqual(trial["corpus"], CONFIG["corpus"])
            self.assertEqual(trial["qrels"], CONFIG["selection_sha256"])
            self.verify_trials(trial["trials"], trial["summary"], load_questions("selection"))

    def test_strategy_comparison(self):
        winner = select_encoder(self.selection)
        self.assertEqual(self.strategy["encoder"], winner["repo"])
        self.assertEqual(self.strategy["matrix_sha256"], winner["matrix_sha256"])
        self.assertEqual(self.strategy["qrels"], CONFIG["test_sha256"])
        runs = self.strategy["trials"]
        for key, trials in runs.items():
            self.verify_trials(trials, self.strategy["summaries"][key], load_questions("test"))
        for dense, hybrid, trial in zip(runs["dense"], runs["hybrid"], runs["rerank"], strict=True):
            scores = {}
            for source in [dense["ranking"], hybrid["bm25_ranking"]]:
                for rank, item in enumerate(source, 1):
                    scores[item] = scores.get(item, 0) + 1 / (rank + CONFIG["rrf_k"])
            self.assertEqual(
                hybrid["ranking"], sorted(scores, key=scores.get, reverse=True)[: CONFIG["depth"]]
            )
            self.assertEqual(
                set(hybrid["ranking"][: CONFIG["rerank_depth"]]), set(trial["ranking"])
            )
            self.assertTrue(
                all(0 < a < b for a, b in zip(trial["rerank_ms"], trial["times_ms"], strict=True))
            )

    @unittest.skipUnless(
        (Path(__file__).parents[1] / "data/processed/chunks.jsonl").exists(), "needs corpus"
    )
    def test_all_ranked_ids_resolve(self):
        ids = {trial["chunk_id"] for trial in load_verified_corpus()}
        runs = [s["trials"] for s in self.selection] + list(self.strategy["trials"].values())
        for trials in runs:
            for trial in trials:
                self.assertTrue(set(trial["ranking"] + trial.get("bm25_ranking", [])) <= ids)


@unittest.skipUnless(
    HAS_NUMPY and importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "requires retrieval dependencies",
)
class RuntimeSearchTests(unittest.TestCase):
    """Use two synthetic vectors to isolate the index lifecycle from model inference."""

    def setUp(self):
        import numpy as np

        from ark_evidence.retrieval import search

        self.search = search
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)
        self.chunks = [dict(chunk_id="a", text="alpha"), dict(chunk_id="b", text="beta")]
        self.encoder = Mock(repo=search.DEFAULT_ENCODER)
        self.encoder.encode_documents.return_value = (np.eye(2, dtype=np.float32), [1, 1], 0)
        self.encoder.encode_query.return_value = np.array([1, 0], dtype=np.float32)
        self.enterContext(patch.object(search, "CACHE", self.cache))
        self.enterContext(patch.object(search, "RetrievalModel", return_value=self.encoder))
        self.enterContext(patch.object(search, "read_chunks", return_value=self.chunks))

    def test_first_query_builds_then_reuses_index(self):
        first = self.search.SearchIndex().retrieve("alpha", k=1)
        second = self.search.SearchIndex().retrieve("alpha", k=1)
        self.assertEqual(first, second)
        self.assertEqual(first, [self.chunks[0]])
        self.encoder.encode_documents.assert_called_once_with(["alpha", "beta"])

    def test_changed_content_and_corrupt_cache_trigger_rebuild(self):
        self.search.SearchIndex()
        self.chunks[0]["text"] = "changed"
        self.search.SearchIndex()
        self.encoder.encode_documents.assert_called_with(["changed", "beta"])
        (self.cache / "runtime.npz").write_bytes(b"invalid")
        self.search.SearchIndex()
        self.assertEqual(self.encoder.encode_documents.call_count, 3)

    def test_runtime_download_uses_only_the_default_encoder(self):
        from ark_evidence.retrieval import download

        with patch.object(download, "download_model_file") as fetch:
            download.download_models(runtime=True)
        files = {call.args[0][:2] for call in fetch.call_args_list}
        self.assertEqual(
            files,
            {(download.DEFAULT_ENCODER, name) for name in download.LOCK[download.DEFAULT_ENCODER]},
        )
