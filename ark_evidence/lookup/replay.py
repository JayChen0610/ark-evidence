"""Replay synthetic single-goal sessions and independently check the returned answers.

The default exercises tool execution in isolation. Pass --model to also use the
local verification model. Neither path reads the evaluation question sets.
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ark_evidence.language import SOURCE_TEXT
from ark_evidence.paths import RESULTS
from ark_evidence.qa.generation import read_verified_source

from . import runtime

DEADLINE, DELAY = 0.04, 0.4
OUT = RESULTS / "evaluation"
# These expected results are specified independently of the tool's own cards.
SECTIONS = SOURCE_TEXT["replay_sections"]
FIELDS = SOURCE_TEXT["replay_fields"]
# Input, expected number of choices at each clarification, final target.
MULTI = SOURCE_TEXT["replay_multi"]
FAULTS = SOURCE_TEXT["replay_faults"]


def scenarios():
    for i, (question, section) in enumerate(SECTIONS, 1):
        yield f"S{i:02}", "normal", [question], {"section": section}, [], None
    for i, (question, name, value) in enumerate(FIELDS, 1):
        yield f"P{i:02}", "normal", [question], {"parameter": name, "default": value}, [], None
    for i, (questions, counts, target) in enumerate(MULTI, 1):
        yield f"M{i:02}", "multiturn", questions, target, counts, None
    for i, (question, route, fault, status, action) in enumerate(FAULTS, 1):
        yield (
            f"F{i:02}",
            "fault",
            [question],
            dict(route=route, status=status, action=action),
            [],
            fault,
        )


def delayed(*args, **kwargs):
    time.sleep(DELAY)
    raise RuntimeError("late result")


def broken(*args, **kwargs):
    raise RuntimeError("injected tool exception")


def check(actual, expected, turn, count, fault):
    """Keep errors in the saved run instead of dropping failed trials."""
    errors = []
    trace = actual.get("trace", {})
    route = expected.get("route", "directory" if "section" in expected else "parameter")
    action = "clarify" if count is not None else expected.get("action", "answer")
    status = expected.get("status", "ok")
    fallback = "bm25" if fault else None
    if (actual["turn"], actual["action"], actual["route"]) != (turn, action, route):
        errors.append(f"Turn {turn} expected {route} / {action}")
    if (trace.get("tool"), trace.get("status"), trace.get("fallback")) != (route, status, fallback):
        errors.append(f"Unexpected trace on turn {turn}")
    if action == "clarify":
        options = actual.get("choices", [])
        if not actual.get("session") or not actual.get("message") or len(options) != count:
            errors.append("Missing session or incorrect choice count")
        if len({opt["id"] for opt in options if opt.get("label")}) != count:
            errors.append("Missing or duplicate choices")
    elif action == "answer":
        for key, value in expected.items():
            if key == "section":
                if value not in actual.get(key, ""):
                    errors.append("Section mismatch")
            elif actual.get(key) != value:
                errors.append(f"{key} mismatch")
        citations = actual.get("evidence", [])
        if (
            not citations
            or actual.get("url") != citations[0]["url"]
            or actual.get("section") != " → ".join(citations[0]["path"])
        ):
            errors.append("Missing or inconsistent section link")
        if not actual.get("claims") or any(
            not claim["refs"] or not all(1 <= ref <= len(citations) for ref in claim["refs"])
            for claim in actual["claims"]
        ):
            errors.append("Missing claim or invalid citation index")
    elif action == "search":
        if not actual.get("evidence") or "keyword search" not in actual.get("message", "").lower():
            errors.append("Missing search results")
    elif actual.get("evidence") or not actual.get("message"):
        errors.append("Unsafe double failure")
    if action != "answer" and actual.get("claims"):
        errors.append("Clarification or fallback contains claims")
    if fault == "delay" and trace.get("ms", math.inf) >= DELAY * 1000:
        errors.append("Waited for the full injected delay")
    for item in actual.get("evidence", []):
        meta, lines = read_verified_source(item["doc_id"])
        if (
            meta["url"] != item["url"]
            or not 1 <= item["line"] <= len(lines)
            or lines[item["line"] - 1] != item["quote"]
        ):
            errors.append("Source or link mismatch")
    return errors


def replay_case(case, log, *, model=False):
    ident, group, questions, expected, counts, fault = case
    options = dict(user=ident, log=log, qa_fn=broken)
    if not model:
        options["scorer"] = lambda q, r: 1
    if fault:
        options.update(lookup_fn=delayed if fault == "delay" else broken, deadline=DEADLINE)
    context = (
        patch.object(runtime, "ordinary_index", side_effect=OSError("injected"))
        if fault == "double_failure"
        else nullcontext()
    )
    session = None
    turns, errors = [], []
    with context:
        for index, question in enumerate(questions):
            result = runtime.turn(question, session=session, **options)
            count = counts[index] if index < len(counts) else None
            errors.extend(check(result, expected, index + 1, count, fault))
            session = result.pop("session", None)
            turns.append(dict(question=question, **result))
            if count is not None and not session:
                break
    return dict(
        id=ident,
        group=group,
        expected=expected,
        expected_choices=counts,
        fault=fault,
        turns=turns,
        passed=not errors,
        errors=errors,
    )


def summarize(events):
    metrics = runtime.statistics(events)
    times = sorted(e["tool_ms"] for e in events if e["tool_ms"] is not None)
    metrics["tool_p95_ms"] = times[math.ceil(0.95 * len(times)) - 1] if times else None
    return metrics


def run(*, model=False):
    sessions, events, grouped = [], [], {}
    with TemporaryDirectory() as temp:
        for case in scenarios():
            log = Path(temp) / f"{case[0]}.jsonl"
            record = replay_case(case, log, model=model)
            sessions.append(record)
            rows = (
                [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            )
            if (
                len(rows) != len(record["turns"])
                or len({row["sid"] for row in rows}) != 1
                or len({row["user"] for row in rows}) != 1
            ):
                record["passed"] = False
                record["errors"].append("Missing session log or mismatched user or session")
            events.extend(rows)
            grouped.setdefault(record["group"], []).extend(rows)
    failed = [entry["id"] for entry in sessions if not entry["passed"]]
    return dict(
        verification="local_model" if model else "fixed_score_1",
        policy=runtime.settings(),
        fault_deadline_ms=1000 * DEADLINE,
        injected_delay_ms=1000 * DELAY,
        summary=summarize(events),
        groups={g: summarize(rows) for g, rows in grouped.items()},
        checks=dict(passed=len(sessions) - len(failed), total=len(sessions), failed_ids=failed),
        sessions=sessions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Also enable local MLX verification")
    args = parser.parse_args()
    report = run(model=args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("replay-model.json" if args.model else "replay.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "sessions"}, ensure_ascii=False, indent=2
        )
    )
    for row in report["sessions"]:
        if not row["passed"]:
            print(row["id"], row["errors"])
    if report["checks"]["failed_ids"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
