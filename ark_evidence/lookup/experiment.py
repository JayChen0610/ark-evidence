"""Record candidates before thresholding. Cache only offline, keyed by generator inputs."""

import argparse
import json
from datetime import datetime
from hashlib import sha256
from time import perf_counter

from ark_evidence.corpus.build import build_corpus
from ark_evidence.corpus.sources import write_json
from ark_evidence.paths import BENCHMARKS, CACHE, RESULTS
from ark_evidence.qa.generation import generate_draft
from ark_evidence.qa.validation import check_support
from ark_evidence.retrieval.metrics import CONFIG

from .quality import (
    DISAMBIGUATE,
    FIELD_CHECK,
    FIELD_CHOICE,
    PROMPTS,
    VERIFY,
    confidence,
    local_index,
    local_model,
    record_text,
    verifier,
)

OUT = RESULTS / "evaluation"
DATASET = BENCHMARKS / "lookup.json"


def questions(split):
    path = DATASET.with_name(split + ".json") if split in {"blind", "acceptance"} else DATASET
    return [q for q in json.loads(path.read_text()) if q["split"] == split]


def key(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cached(tag, value, calculate):
    file = CACHE / "evaluation" / tag / (key(value) + ".json")
    if file.exists():
        return json.loads(file.read_text())
    result = calculate()
    write_json(file, result)
    return result


def qa(question, prompt, depth):
    def run():
        draft = generate_draft(
            question, local_index(), local_model(), prompt=PROMPTS[prompt], depth=depth
        )
        return check_support(question, draft)

    return cached(
        "qa",
        [CONFIG["corpus"], question, PROMPTS[prompt], depth, "hybrid", local_model().name],
        run,
    )


def score(question, result):
    return cached(
        "score",
        [verifier(result), record_text(question, result), local_model().name],
        lambda: confidence(local_model(), question, result),
    )


def run(split, prompt, depth, plain, revised=False, final=False):
    from .runtime import ask

    build_corpus(True)
    cases = questions(split)
    assert len(cases) == 48 and len(set(q["id"] for q in cases)) == 48
    name = f"{split}-{'plain-' if plain else ''}{prompt}-{depth}"
    if final:
        name += "-final"
    elif revised:
        name += "-v2"
    policy = dict(prompt=prompt, threshold=0, depth=depth)
    records = dict(
        name=name,
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        model=local_model().name,
        encoder=local_index().name,
        corpus=CONFIG["corpus"],
        questions_hash=key(cases),
        prompt=PROMPTS[prompt],
        verifier=VERIFY,
        disambiguation=DISAMBIGUATE,
        field_check=FIELD_CHECK,
        field_choice=FIELD_CHOICE,
        depth=depth,
        tools=not plain,
        trials=[],
    )
    for case in cases:
        start = perf_counter()
        q = case["question"]
        result = ask(q, policy=policy, qa_fn=qa, scorer=score, tools=not plain)
        print(
            name,
            case["id"],
            result["route"],
            result["action"],
            result.get("confidence", "-"),
            result.get("reason", ""),
            round(perf_counter() - start, 2),
            flush=True,
        )
        if result["route"] == "bm25" or result.get("trace", {}).get("fallback"):
            raise RuntimeError("Degraded run, check local inference and tools")
        records["trials"].append(dict(id=case["id"], question=q, **result))
        write_json(OUT / (name + ".json"), records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test", "blind", "acceptance"])
    p.add_argument("--prompt", nargs="+", choices=list(PROMPTS), default=["A"])
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--revised", action="store_true")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    for prompt in args.prompt:
        run(args.split, prompt, args.depth, args.plain, args.revised, args.final)
