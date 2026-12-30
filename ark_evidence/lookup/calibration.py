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
        raise ValueError("抽检批次与题目、回答或模型评分不符")
    reviews = record.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != len(rows) or not rows:
        raise ValueError("抽检条数不符")
    pairs = {}
    for row, review in zip(rows, reviews, strict=True):
        key = row["id"]
        if not isinstance(review, dict) or key != review.get("id") or key in pairs:
            raise ValueError("题号重复或顺序不符")
        model, human = row["judge"]["score"], review.get("score")
        if any(type(s) is not int or s not in (0, 1) for s in (model, human)):
            raise ValueError(f"{key} 未评完或分数无效")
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
        raise ValueError("逐题重算与导出汇总不一致")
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
        raise ValueError("导出或评分时间无效")
    return dt


def extract(rows, raw):
    """Validate before persisting. Only ID and score are needed to reproduce the comparison."""
    backup = json.loads(raw)
    if not isinstance(backup, dict) or backup.get("schema") != "ark-review-v1":
        raise ValueError("抽检备份格式不符")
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
            raise ValueError("备注无效")
        if timestamp(review.get("updated_at")) > exported:
            raise ValueError("评分时间晚于导出时间")
        decisions.append(dict(id=review["id"], score=review["score"]))
    return dict(record, reviews=decisions)


def main():
    parser = argparse.ArgumentParser(description="核对人工抽检 JSON 并提取脱敏评分")
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()
    rows = json.loads((RESULTS / "evaluation/review-sample.json").read_text())
    record = extract(rows, args.backup.read_bytes())
    if RECORD.exists() and json.loads(RECORD.read_text()) != record:
        parser.error("已有不同的评分记录，请先单独存档原记录")
    write_json(RECORD, record)
    print(compare(rows, record))


if __name__ == "__main__":
    main()
