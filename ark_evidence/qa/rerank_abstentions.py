"""Diagnostic rerank run restricted to refusals. Never overwrites the original experiment."""

import argparse
from datetime import datetime
from statistics import median
from time import perf_counter

from ark_evidence.corpus.sources import write_json
from ark_evidence.qa.citation_report import audit_run, verify_citations
from ark_evidence.qa.generation import generate_draft
from ark_evidence.qa.providers import MLXGenerator
from ark_evidence.qa.validation import check_support
from ark_evidence.retrieval.metrics import (
    CONFIG,
    RESULTS,
    load_questions,
    load_verified_corpus,
)


def retry_abstentions(device):
    from ark_evidence.retrieval.search import SearchIndex

    data, checks = audit_run()
    if data["mode"] != "hybrid":
        raise ValueError("This diagnostic requires the hybrid baseline.")
    index = SearchIndex("rerank", device)
    refs = {r["chunk_id"]: r for r in load_verified_corpus()}
    model = MLXGenerator()
    items = []
    questions = load_questions("test")
    for q, draft, check in zip(
        questions, data["trials"][: len(questions)], checks["checks"][: len(questions)], strict=True
    ):
        if check["final_action"] != "refuse":
            continue
        start = perf_counter()
        raw = generate_draft(q["question"], index, model)
        final = check_support(q["question"], raw)
        ms = round((perf_counter() - start) * 1000, 1)
        verify_citations(raw, refs)
        verify_citations(final, refs)

        def covered(ids, requirements=q["expected"]):
            return sum(bool(set(ids) & set(g["any_of"])) for g in requirements)

        items.append(
            dict(
                id=q["id"],
                question=q["question"],
                ms=ms,
                original_ms=draft["ms"],
                before=covered(draft["candidates"]),
                after=covered(raw["candidates"]),
                cited=covered([e["chunk_id"] for e in final["evidence"]]),
                required=len(q["expected"]),
                draft=raw,
                result=final,
            )
        )
        print(q["id"], ms, final["action"], flush=True)
    if not items:
        raise ValueError("No false abstentions to retry.")
    report = dict(
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=model.name,
        reranker=CONFIG["reranker"],
        device=device,
        median_retry_ms=median(x["ms"] for x in items),
        trials=items,
    )
    write_json(RESULTS / "rerank_abstentions.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    retry_abstentions(p.parse_args().device)
