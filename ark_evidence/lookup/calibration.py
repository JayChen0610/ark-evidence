"""Match a complete browser export to the exact blind queue. Do not expose review notes."""

import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from ark_evidence.corpus.sources import write_json
from ark_evidence.paths import BENCHMARKS, RESULTS

RECORD = BENCHMARKS / "review-scores.json"


def fingerprint(rows):
    # Mirror JSON.stringify on the queue's strings, integer line numbers and scores.
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def compare(rows, record):
    """Recompute the browser counters from individual decisions, including both error directions."""
    if record.get("dataset") != fingerprint(rows):
        raise ValueError("Review batch differs from the questions, responses or model scores")
    reviews = record.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != len(rows) or not rows:
        raise ValueError("Review count does not match the sample size")
    pairs = {}
    for row, review in zip(rows, reviews, strict=True):
        key = row["id"]
        if not isinstance(review, dict) or key != review.get("id") or key in pairs:
            raise ValueError("Duplicate or out-of-order case ID")
        model, human = row["judge"]["score"], review.get("score")
        if any(type(s) is not int or s not in (0, 1) for s in (model, human)):
            raise ValueError(f"{key} has a missing or invalid score")
        pairs[key] = (model, human)

    n = len(rows)
    agree = sum(m == h for m, h in pairs.values())
    counts = dict(
        total=n,
        reviewed=n,
        comparable=n,
        agree=agree,
        false_pass=sum(m > h for m, h in pairs.values()),
        false_fail=sum(m < h for m, h in pairs.values()),
        agreement=agree / n,
    )
    if record.get("summary") != counts:
        raise ValueError("Recomputed scores disagree with the exported summary")
    return dict(
        **counts,
        dataset=record["dataset"],
        source_sha256=record["source_sha256"],
        both_pass=sum(m == h == 1 for m, h in pairs.values()),
        both_fail=sum(m == h == 0 for m, h in pairs.values()),
        disagreements=sorted(k for k, (m, h) in pairs.items() if m != h),
        action_conflicts=sorted(
            r["id"] for r in rows if pairs[r["id"]] == (1, 1) and r["expected"] != r["action"]
        ),
    )


def timestamp(value):
    if not isinstance(value, str) or (dt := datetime.fromisoformat(value)).tzinfo is None:
        raise ValueError("Invalid export or review timestamp")
    return dt


def extract(rows, raw):
    """Validate before persisting. Only ID and score are needed to reproduce the comparison."""
    backup = json.loads(raw)
    if not isinstance(backup, dict) or backup.get("schema") != "ark-review-v1":
        raise ValueError("Unrecognized review backup format")
    record = dict(
        dataset=backup.get("dataset"),
        source_sha256=sha256(raw).hexdigest(),
        reviews=backup.get("reviews"),
        summary=backup.get("summary"),
    )
    compare(rows, record)
    exported = timestamp(backup.get("exported_at"))
    decisions = []
    for review in record["reviews"]:
        note = review.get("note")
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("Invalid review note")
        if timestamp(review.get("updated_at")) > exported:
            raise ValueError("Review timestamp falls after export")
        decisions.append(dict(id=review["id"], score=review["score"]))
    return dict(record, reviews=decisions)


def main():
    parser = argparse.ArgumentParser(
        description="Validate a review backup and extract anonymized scores"
    )
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()
    rows = json.loads((RESULTS / "evaluation/review-sample.json").read_text())
    record = extract(rows, args.backup.read_bytes())
    if RECORD.exists() and json.loads(RECORD.read_text()) != record:
        parser.error("A different score record exists. Archive it before importing another backup.")
    write_json(RECORD, record)
    print(compare(rows, record))


if __name__ == "__main__":
    main()
