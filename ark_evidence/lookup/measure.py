"""Apply a threshold to frozen candidates. Neither generation nor grading sees split metrics."""

import json
from collections import Counter
from functools import lru_cache

from ark_evidence.corpus.build import read_chunks, validate_chunk
from ark_evidence.corpus.sources import write_json
from ark_evidence.qa.generation import citation_at, read_verified_source

from .experiment import OUT, key, questions
from .quality import gate

GRID = [
    0,
    0.01,
    0.1,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.98,
    0.99,
    0.995,
    0.999,
    0.9995,
    1,
]
TYPES = ["retrieval", "interpretation", "expression"]


@lru_cache(maxsize=1)
def chunks():
    return {c["chunk_id"]: c for c in read_chunks()}


def intact(r):
    try:
        for item in r["evidence"]:
            row = chunks()[item["chunk_id"]]
            validate_chunk(row, *read_verified_source(row["doc_id"]))
            if citation_at(row, item["line"]) != item:
                return False
        return bool(r["claims"]) and all(
            c["text"].strip()
            and c["refs"]
            and all(type(i) is int and 1 <= i <= len(r["evidence"]) for i in c["refs"])
            for c in r["claims"]
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def load(name, graded_at=0):
    run = json.loads((OUT / (name + ".json")).read_text())
    grades = json.loads((OUT / f"{name}-judge-{graded_at:g}.json").read_text())
    cases = questions(name.split("-")[0])
    if (
        len(cases) != 48
        or key(cases) != run["questions_hash"]
        or grades["run"] != key(run)
        or grades["threshold"] != graded_at
        or len(grades["trials"]) != 48
    ):
        raise ValueError("Candidate, corpus or judge mismatch")
    data = []
    for case, r in zip(cases, run["trials"], strict=True):
        assert r["id"] == case["id"] and r["question"] == case["question"]
        j = grades["trials"][r["id"]]
        data.append((case, r, j, intact(r)))
    return data


def grade_rows(data, t, param=None):
    for case, raw, j, verified in data:
        result = gate(raw, t, param)
        answered = result["action"] == "answer"
        positive = case["expected"] == "answer"
        refs = [e["chunk_id"] for e in result["evidence"]]
        hit = bool(set(case["gold"]).intersection(refs))
        supported = answered and verified and hit and j["support"] == 1
        ok = (supported and j["score"] == 1) if positive else result["action"] == "refuse"
        failure = ""
        if not ok:
            if not positive:
                failure = "interpretation"
            elif result.get("reason") in ("threshold", "ambiguous", "missing_target"):
                failure = "interpretation"
            elif raw.get("reason") == "validation" or (answered and not verified):
                failure = "expression"
            elif not (set(case["gold"]) & (set(raw.get("candidates", [])) | set(refs))):
                failure = "retrieval"
            elif not answered or j["score"] != 1:
                failure = "interpretation"
            else:
                failure = "expression"
        yield dict(
            case=case,
            result=result,
            judge=j,
            ok=ok,
            failure=failure,
            supported=supported,
            correct_source=hit,
            intact=answered and verified,
        )


def metrics(rows):
    pos = [a for a in rows if a["case"]["expected"] == "answer"]
    neg = [a for a in rows if a["case"]["expected"] == "refuse"]
    answer = [a for a in rows if a["result"]["action"] == "answer"]
    bad = sum(not a["ok"] for a in answer)
    nref = sum(a["result"]["action"] == "refuse" for a in neg)
    forced = sum(a["result"]["action"] == "answer" for a in neg)
    loss = sum(a["result"]["action"] != "answer" for a in pos)
    support = sum(a["supported"] for a in answer)
    refuse = sum(a["result"]["action"] == "refuse" for a in rows)
    outcomes = Counter(a["failure"] for a in rows if a["failure"])
    return dict(
        total=len(rows),
        positive=len(pos),
        negative=len(neg),
        answered=len(answer),
        accepted=sum(a["ok"] for a in rows),
        wrong=bad,
        error_rate=bad / len(rows),
        correct_refusals=nref,
        forced=forced,
        forced_rate=forced / len(neg),
        uncovered_refusal=nref / len(neg),
        false_rejections=loss,
        false_refusal=loss / len(pos),
        refused=refuse,
        refusal=refuse / len(rows),
        supported=support,
        support=support / len(answer) if answer else None,
        intact=sum(a["intact"] for a in answer),
        failures={k: outcomes[k] for k in TYPES},
    )


def select():
    sweep = []
    for tag in "AB":
        data = load(f"dev-{tag}-3")
        for t in GRID:
            m = metrics(list(grade_rows(data, t)))
            feasible = (
                (m["support"] or 0) >= 0.95
                and m["uncovered_refusal"] >= 0.90
                and m["false_refusal"] <= 0.10
            )
            sweep.append(dict(prompt=tag, threshold=t, feasible=feasible, **m))
    choice = max(
        sweep,
        key=lambda x: (
            x["feasible"],
            x["accepted"],
            -x["wrong"],
            -x["false_rejections"],
            -abs(x["threshold"] - 0.5),
            x["prompt"] == "A",
        ),
    )
    policy = dict(prompt=choice["prompt"], threshold=choice["threshold"], depth=3)
    write_json(OUT / "sweep.json", sweep)
    write_json(OUT / "dev-selection.json", policy)
    # The first holdout becomes calibration data after its initial measurement.
    pool = load("dev-A-3", 0.5) + load("test-A-3", 0.5)
    extended = []
    for threshold in sorted(GRID + [0.96, 0.97]):
        extended.append(dict(threshold=threshold, **metrics(list(grade_rows(pool, threshold)))))
    write_json(OUT / "combined-sweep.json", extended)
    print("First development choice", policy, choice)


if __name__ == "__main__":
    select()
