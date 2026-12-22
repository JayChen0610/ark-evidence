"""Compare retrieval strategies on the test split with the selected encoder fixed."""

import argparse
import hashlib
import json
from statistics import mean, median

import numpy as np

from ark_evidence.corpus.sources import write_json
from ark_evidence.paths import CACHE

from .encoder import shuffled_indices, warm_up
from .metrics import (
    CONFIG,
    RESULTS,
    encoder_result_path,
    load_questions,
    load_verified_corpus,
    score_ranking,
    select_encoder,
    summarize_trials,
)
from .search import MODES, SearchIndex


def load_encoder_selection() -> dict:
    reports = []
    for index, repo in enumerate(CONFIG["models"]):
        report = json.loads((encoder_result_path(index)).read_text(encoding="utf-8"))
        if (
            report["repo"] != repo
            or report["qrels"] != CONFIG["selection_sha256"]
            or report["corpus"] != CONFIG["corpus"]
            or not report.get("matrix_sha256")
        ):
            raise ValueError(f"Invalid selection report for {repo}. Rerun encoder selection.")
        reports.append(report)
    return select_encoder(reports)


def load_benchmark_index(report: dict, device: str) -> SearchIndex:
    if report["device"] != device:
        raise ValueError("Use the same device as the encoder selection run.")
    chunks = load_verified_corpus()
    index = CONFIG["models"].index(report["repo"])
    with np.load(CACHE / f"{index}.npz", allow_pickle=False) as cache:
        matrix = cache["values"]
        if (
            cache["ids"].tolist() != [chunk["chunk_id"] for chunk in chunks]
            or str(cache["model"]) != report["repo"]
            or hashlib.sha256(matrix.tobytes()).hexdigest() != report["matrix_sha256"]
        ):
            raise ValueError("Cached index does not match the encoder selection run.")
    return SearchIndex("rerank", device, chunks=chunks, matrix=matrix, repo=report["repo"])


def record_trial(trial, question, mode, result, chunk_ids):
    trial["times_ms"].append(result.elapsed_ms)
    if mode == "rerank":
        trial.setdefault("rerank_ms", []).append(result.rerank_ms)
    order = result.indices[: CONFIG["depth"]]
    ranking = [chunk_ids[i] for i in order]
    if "ranking" not in trial:
        trial.update(
            ranking=ranking,
            scores=[float(result.scores[i]) for i in order],
            **score_ranking(question, ranking),
        )
        if mode == "hybrid":
            trial["bm25_ranking"] = [chunk_ids[i] for i in result.lexical_indices]
    else:
        depth = CONFIG["rerank_depth"]
        if trial["ranking"][:depth] != ranking[:depth]:
            raise ValueError(f"Inconsistent ranking across runs for {question['id']}, {mode}")


def benchmark_strategies(device: str) -> None:
    report = load_encoder_selection()
    index = load_benchmark_index(report, device)
    questions = load_questions("test")
    chunk_ids = [chunk["chunk_id"] for chunk in index.rows]
    document_by_id = dict(zip(chunk_ids, index.documents, strict=True))
    trials = {mode: [dict(id=q["id"], times_ms=[]) for q in questions] for mode in MODES}
    warm_up(index.encoder, index.matrix)
    # Prime the actual input shapes once per question, without caching answers.
    for question in questions:
        index.rank(question["question"], "rerank")

    for repeat in range(CONFIG["repeats"]):
        for i in shuffled_indices(len(questions), repeat):
            question = questions[i]
            offset = (i + repeat) % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                result = index.rank(question["question"], mode)
                record_trial(trials[mode][i], question, mode, result, chunk_ids)
            shortlist = trials["hybrid"][i]["ranking"][: CONFIG["rerank_depth"]]
            if set(trials["rerank"][i]["ranking"]) != set(shortlist):
                raise ValueError("Reranking changed the set of hybrid candidates.")
        print("Completed repetition", repeat + 1, flush=True)

    summaries = {mode: summarize_trials(runs) for mode, runs in trials.items()}
    rerank_times = [ms for trial in trials["rerank"] for ms in trial["rerank_ms"]]
    max_pair_tokens = 0
    for question, trial in zip(questions, trials["rerank"], strict=True):
        pairs = [(question["question"], document_by_id[chunk_id]) for chunk_id in trial["ranking"]]
        encoded = index.reranker.tokenizer(pairs, verbose=False)["input_ids"]
        max_pair_tokens = max(max_pair_tokens, max(map(len, encoded)))
    rerank_only = dict(
        mean_ms=mean(rerank_times), p50_ms=median(rerank_times), max_pair_tokens=max_pair_tokens
    )
    result = dict(
        encoder=report["repo"],
        reranker=CONFIG["reranker"],
        device=device,
        dtype=report["dtype"],
        corpus=CONFIG["corpus"],
        qrels=CONFIG["test_sha256"],
        matrix_sha256=report["matrix_sha256"],
        summaries=summaries,
        rerank_only=rerank_only,
        trials=trials,
    )
    write_json(RESULTS / "retrieval.json", result)
    print(summaries, rerank_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    benchmark_strategies(parser.parse_args().device)
