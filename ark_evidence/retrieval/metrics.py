"""Frozen relevance judgments and query-level retrieval metrics."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from ark_evidence.corpus.build import read_chunks
from ark_evidence.paths import BENCHMARKS, RESULTS

CONFIG = json.loads((BENCHMARKS / "protocol.json").read_text(encoding="utf-8"))


def encoder_result_path(index: int) -> Path:
    model = CONFIG["models"][index].rsplit("/", 1)[-1].lower()
    return RESULTS / f"encoder-{model}.json"


def load_questions(split: str) -> list[dict]:
    raw = (BENCHMARKS / f"{split}.json").read_bytes()
    # Frozen runs sign the original UTF-8 JSON. Keep that identity across ASCII exports.
    questions = json.loads(raw)
    canonical = (json.dumps(questions, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != CONFIG[f"{split}_sha256"]:
        raise ValueError(f"Question set {split} differs from the frozen protocol.")
    return questions


def load_verified_corpus() -> list[dict]:
    """Validate corpus identity, label coverage, and disjoint evaluation splits."""
    chunks = list(read_chunks())
    chunk_ids = {chunk["chunk_id"] for chunk in chunks}
    fingerprint = hashlib.sha256("\n".join(sorted(chunk_ids)).encode()).hexdigest()
    if len(chunk_ids) != len(chunks) or fingerprint != CONFIG["corpus"]:
        raise ValueError("The corpus does not match the frozen protocol.")

    seen_ids = set()
    for split, size in [("selection", 16), ("test", 32)]:
        questions = load_questions(split)
        categories = Counter(q["topic"] for q in questions)
        if len(questions) != size or len({q["id"] for q in questions}) != size:
            raise ValueError(f"Unexpected number of distinct questions in {split}.")
        if len(categories) != 4 or any(count != size // 4 for count in categories.values()):
            raise ValueError(f"Unbalanced topics in {split}.")
        groups = [group["any_of"] for question in questions for group in question["expected"]]
        if any(not question["expected"] for question in questions) or not all(groups):
            raise ValueError(f"Missing evidence labels in {split}.")
        labels = {chunk_id for group in groups for chunk_id in group}
        if not labels <= chunk_ids or seen_ids.intersection(labels):
            raise ValueError(f"Unknown or overlapping evidence IDs in {split}.")
        seen_ids.update(labels)
    return chunks


def score_ranking(question: dict, ranking: list[str]) -> dict:
    """Count each evidence group once, at the first rank of an accepted chunk."""
    ranks = []
    for group in question["expected"]:
        rank = next(
            (i for i, chunk_id in enumerate(ranking, 1) if chunk_id in group["any_of"]), None
        )
        ranks.append(rank)
    hits = [rank for rank in ranks if rank and rank <= 3]
    return dict(
        ranks=ranks,
        recall3=len(hits) / len(ranks),
        hit3=int(bool(hits)),
        full3=int(len(hits) == len(ranks)),
        mrr3=1 / min(hits) if hits else 0,
    )


def summarize_trials(trials: list[dict]) -> dict:
    """Aggregate quality per question and latency per measured execution."""
    times = [ms for trial in trials for ms in trial["times_ms"]]
    summary = {
        key: mean(trial[key] for trial in trials) for key in ("recall3", "hit3", "full3", "mrr3")
    }
    return dict(
        summary,
        n=len(trials),
        mean_ms=mean(times),
        p50_ms=median(times),
        p95_ms=sorted(times)[math.ceil(len(times) * 0.95) - 1],
    )


def select_encoder(reports: list[dict]) -> dict:
    def selection_key(report):
        metrics = report["summary"]
        return tuple(
            -metrics["mean_ms"] if key == "lower_mean_ms" else metrics[key]
            for key in CONFIG["criterion"]
        )

    if len({report["device"] for report in reports}) != 1:
        raise ValueError("Latency comparisons require a single device.")
    return max(reports, key=selection_key)


if __name__ == "__main__":
    print(len(load_verified_corpus()), "chunks")
    for split in ("selection", "test"):
        questions = load_questions(split)
        print(
            split,
            len(questions),
            "questions",
            sum(len(q["expected"]) for q in questions),
            "evidence groups",
        )
