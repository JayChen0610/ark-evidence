"""Measure CPU time for BM25 and fusion by replaying the same dense candidates."""

import json
import math
from statistics import mean, median
from time import perf_counter_ns

from ark_evidence.corpus.sources import write_json

from .lexical import BM25, reciprocal_rank_fusion
from .metrics import CONFIG, RESULTS, load_questions, load_verified_corpus


def benchmark_fusion_overhead() -> None:
    experiment = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    chunks = load_verified_corpus()
    index = BM25([chunk["text"] for chunk in chunks])
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    positions = {chunk_id: i for i, chunk_id in enumerate(chunk_ids)}
    timings = []
    trials = experiment["trials"]
    for question, dense, hybrid in zip(
        load_questions("test"), trials["dense"], trials["hybrid"], strict=True
    ):
        dense_order = [positions[chunk_id] for chunk_id in dense["ranking"]]
        times = []
        for repeat in range(1 + CONFIG["repeats"]):
            start = perf_counter_ns()
            lexical_order, _ = index.rank(question["question"])
            fused_order, _ = reciprocal_rank_fusion(dense_order, lexical_order)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if repeat:
                times.append(elapsed_ms)
            if [chunk_ids[i] for i in fused_order[: CONFIG["depth"]]] != hybrid["ranking"]:
                raise ValueError(f"Fusion replay mismatch for {question['id']}")
        timings.append(dict(id=question["id"], times_ms=times))
    samples = [ms for trial in timings for ms in trial["times_ms"]]
    summary = dict(
        matrix_sha256=experiment["matrix_sha256"],
        n=len(samples),
        mean_ms=mean(samples),
        p50_ms=median(samples),
        p95_ms=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    )
    print(summary)
    write_json(RESULTS / "fusion_latency.json", dict(summary, trials=timings))


if __name__ == "__main__":
    benchmark_fusion_overhead()
