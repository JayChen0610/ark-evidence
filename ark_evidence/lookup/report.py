"""Build the local audit, CSV breakdown and blind human review queue from recorded outputs."""

import csv
import json
import random
from pathlib import Path

from ark_evidence.corpus.sources import write_json
from ark_evidence.english import gloss
from ark_evidence.qa.generation import build_context

from .calibration import RECORD, compare
from .curve import tradeoff_chart
from .measure import OUT, TYPES, chunks, grade_rows, load, metrics
from .quality import settings

ROUTES = {
    "parameter": "Parameter",
    "directory": "Directory",
    "qa": "General Q&A",
    "guard": "Safety check",
}
ACTIONS = {"answer": "Answer", "refuse": "Refuse", "clarify": "Clarify", "search": "Search"}
HERE = Path(__file__).parent


def read(file):
    return json.loads((OUT / file).read_text())


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")


def table(file, rows):
    with (OUT / file).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(gloss(rows))


def summarize(row, stage):
    c, r, j = row["case"], row["result"], row["judge"]
    return {
        "Stage": stage,
        "ID": c["id"],
        "Question": c["question"],
        "Category": ROUTES[c["route"]],
        "Route": ROUTES.get(r["route"], r["route"]),
        "Expected": ACTIONS[c["expected"]],
        "Action": ACTIONS[r["action"]],
        "Reference": c["point"],
        "Response": " ".join(a["text"] for a in r["claims"]) or r.get("message"),
        "Evidence": " / ".join(" → ".join(e["path"]) + f" L{e['line']}" for e in r["evidence"]),
        "Source": next((e["url"] for e in r["evidence"]), ""),
        "Confidence": r.get("confidence"),
        "Reason": r.get("reason", ""),
        "Judge output": j["raw"],
        "Passed": int(row["ok"]),
        "Supported": int(row["supported"]) if r["action"] == "answer" else "",
        "Failure": row["failure"],
        "Validation errors": " / ".join(r.get("errors", [])),
        "Reference chunks": " | ".join(c["gold"]),
        "Candidates": " | ".join(r.get("candidates", [])),
    }


def sample(row):
    c, r, j = row["case"], row["result"], row["judge"]
    refs = []
    for cid in c["gold"]:
        _, entries = build_context([chunks()[cid]])
        refs.extend(entries.values())
    message = r.get("message", "")
    if r.get("choices"):
        message += " " + "\u3001".join(s["label"] for s in r["choices"])
    return dict(
        id=c["id"],
        question=c["question"],
        expected=c["expected"],
        point=c["point"],
        action=r["action"],
        message=message,
        claims=r["claims"],
        evidence=r["evidence"],
        judge=dict(score=int(j["score"] == 1 and j["support"] != 0), reason=j["reason"]),
        gold_evidence=refs,
    )


def review(base, h, f, v, final):
    # Two difficult legacy cases, all ten prior mistakes, and 24 current cases.
    chosen = [base[i] for i in [1, 15]] + [r for r in h + f if not r["ok"]]
    rng = random.Random(1229)
    for kind in ("directory", "parameter", "qa"):
        for action in ("answer", "refuse"):
            pool = [r for r in v if r["case"]["route"] == kind and r["case"]["expected"] == action]
            rng.shuffle(pool)
            chosen += sorted(pool, key=lambda x: x["ok"])[:4]
    assert len(chosen) == len({r["case"]["id"] for r in chosen}) == 36
    rng.shuffle(chosen)
    data = [sample(r) for r in chosen]
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    calibration = compare(data, record) if record is not None else None
    content = (HERE / "review.html").read_text().replace("__REVIEW_DATA__", encode(data))
    page = OUT / "review.html"
    if not page.exists() or page.read_text() != content:
        page.write_text(content)
    if not (OUT / "review-sample.json").exists() or read("review-sample.json") != data:
        write_json(OUT / "review-sample.json", data)
    if not calibration:
        return None, []

    # The model's assessment, human vote and benchmark action check are distinct.
    latest = {r["case"]["id"]: r for r in final}
    labels = ["Fail", "Pass"]
    stages = {"D": "D retrieval baseline", "H": "H first run", "F": "F first run", "V": "V retest"}
    comparisons = []
    for row, vote in zip(data, record["reviews"], strict=True):
        key = row["id"]
        model, human = row["judge"]["score"], vote["score"]
        now = latest[key]
        comparisons.append(
            {
                "ID": key,
                "Reviewed version": stages[key[0]],
                "Question": row["question"],
                "Model": labels[model],
                "Human": labels[human],
                "Comparison": "Agree"
                if model == human
                else ("False pass" if model else "False fail"),
                "Expected": ACTIONS[row["expected"]],
                "Reviewed action": ACTIONS[row["action"]],
                "Reviewed response": " ".join(c["text"] for c in row["claims"]) or row["message"],
                "Citations": " / ".join(f"{e['doc_id']}.md L{e['line']}" for e in row["evidence"]),
                "Judge rationale": row["judge"]["reason"],
                "Reference": row["point"],
                "Shared pass with wrong action": "Yes"
                if key in calibration["action_conflicts"]
                else "No",
                "Final action": ACTIONS[now["result"]["action"]],
                "Final response": " ".join(c["text"] for c in now["result"]["claims"])
                or now["result"].get("message"),
                "Final verdict": "Pass" if now["ok"] else "Fail",
            }
        )
    table("review-comparison.csv", comparisons)
    return calibration, comparisons


def rows(name, at, apply=None):
    p = settings()["parameter_threshold"] if name.endswith(("-final", "-initial", "-v2")) else None
    return list(grade_rows(load(name, at), at if apply is None else apply, p))


def main():
    policy = settings()
    base = rows("dev-plain-A-3", 0)
    a = rows("dev-A-3", 0)
    b = rows("dev-B-3", 0)
    first = rows("dev-A-3", 0.5)
    h = rows("test-A-3", 0.5)
    f = rows("blind-A-3-v2", 0.96)
    fixed = {k: rows(k + "-A-3-final", 0.96) for k in ["dev", "test", "blind", "acceptance"]}
    original = rows("acceptance-A-3-initial", 0.96)
    v = fixed["acceptance"]
    regression = fixed["dev"] + fixed["test"] + fixed["blind"]
    calibration, comparisons = review(base, h, f, v, regression + v)
    replay = read("replay-model.json")
    assert replay["policy"] == policy and replay["verification"] == "local_model"
    stages = {
        "D retrieval baseline": base,
        "D prompt A": a,
        "D prompt B": b,
        "D threshold 0.50": first,
        "H first run": h,
        "H threshold only": rows("test-A-3", 0.5, 0.96),
        "F first run": f,
        "Regression after fixes": regression,
        "V first run": original,
        "V retest": v,
    }
    all_metrics = {name: metrics(x) for name, x in stages.items()}
    logs = [
        summarize(r, stage)
        for stage, rs in stages.items()
        if stage != "H threshold only"
        for r in rs
    ]
    table("case-details.csv", logs)
    table(
        "validation-comparison.csv",
        [summarize(r, "V first run") for r in original] + [summarize(r, "V retest") for r in v],
    )
    for t in TYPES:
        table(
            t + "-errors.csv", [r for r in logs if r["Failure"] == t and r["Stage"] != "D prompt B"]
        )
    curve = read("combined-sweep.json")
    (OUT / "tradeoff.svg").write_text(tradeoff_chart(curve, policy["threshold"]), encoding="utf-8")
    table(
        "threshold-sweep.csv",
        [
            dict(
                threshold=d["threshold"],
                total=d["total"],
                wrong=d["wrong"],
                error_rate=d["error_rate"],
                refused=d["refused"],
                refusal_rate=d["refusal"],
                false_rejections=d["false_rejections"],
                false_refusal_rate=d["false_refusal"],
                uncovered_refusal_rate=d["uncovered_refusal"],
                citation_support_rate=d["support"],
            )
            for d in curve
        ],
    )
    table(
        "tool-replay.csv",
        [
            dict(
                session=s["id"],
                group=s["group"],
                turn=x["turn"],
                question=x["question"],
                route=x["route"],
                tool_status=x["trace"]["status"],
                tool_ms=x["trace"]["ms"],
                action=x["action"],
                fallback=x["trace"]["fallback"],
                session_passed=s["passed"],
            )
            for s in replay["sessions"]
            for x in s["turns"]
        ],
    )
    summary = dict(
        policy=policy,
        stages=all_metrics,
        tools={k: v for k, v in replay.items() if k != "sessions"},
        sample_size=36,
        calibration=calibration,
    )
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "final-answers.json", regression + v)
    data = dict(
        **summary,
        comparisons=comparisons,
        curve=curve,
        examples=[summarize(r, "First run") for r in h + f if not r["ok"]],
        original=[summarize(r, "V first run") for r in original],
        cases=[summarize(r, "V retest") for r in v],
    )
    html = (HERE / "report.html").read_text().replace("__DATA__", encode(gloss(data)))
    (OUT / "report.html").write_text(html)
    print(
        "Final candidates",
        all_metrics["V retest"],
        "regression",
        all_metrics["Regression after fixes"],
    )


if __name__ == "__main__":
    main()
