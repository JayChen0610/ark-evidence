"""Full local run. Only the question string reaches the pipeline, never relevance labels."""

import argparse
import json
from datetime import datetime
from time import perf_counter

from ark_evidence.corpus.sources import write_json
from ark_evidence.paths import BENCHMARKS, CACHE
from ark_evidence.qa.generation import generate_draft
from ark_evidence.qa.providers import MLXGenerator
from ark_evidence.retrieval.metrics import CONFIG, RESULTS, load_questions

BOUNDARY = BENCHMARKS / "boundary.json"


def evaluate_questions(device, mode):
    from ark_evidence.retrieval.metrics import load_verified_corpus
    from ark_evidence.retrieval.search import SearchIndex

    load_verified_corpus()
    index = SearchIndex(mode, device)
    model = MLXGenerator()
    cases = load_questions("test") + json.loads(BOUNDARY.read_text(encoding="utf-8"))
    trials = []
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "qa-progress.jsonl").open("w", encoding="utf-8") as log:
        for q in cases:
            start = perf_counter()
            result = generate_draft(q["question"], index, model)
            t = round(1000 * (perf_counter() - start), 1)
            row = dict(id=q["id"], question=q["question"], ms=t, **result)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(q["id"], result["action"], t, result.get("errors", []), flush=True)
            trials.append(row)
    write_json(
        RESULTS / "answers.json",
        dict(
            time=datetime.now().astimezone().isoformat(timespec="seconds"),
            model=model.name,
            encoder=index.name,
            device=device,
            mode=mode,
            k=3,
            corpus=CONFIG["corpus"],
            qrels=CONFIG["test_sha256"],
            trials=trials,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    p.add_argument("--mode", choices=["hybrid", "rerank"], default="hybrid")
    args = p.parse_args()
    evaluate_questions(args.device, args.mode)
