"""Verify saved citations against their source lines and replay the answer checks."""

import csv
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import median

from ark_evidence.corpus.build import validate_chunk
from ark_evidence.corpus.sources import write_json
from ark_evidence.english import gloss
from ark_evidence.paths import BENCHMARKS
from ark_evidence.qa.generation import (
    citation_at,
    read_verified_source,
    render_markdown,
)
from ark_evidence.qa.validation import check_support
from ark_evidence.retrieval.metrics import (
    CONFIG,
    RESULTS,
    load_questions,
    load_verified_corpus,
)

from .evaluate import BOUNDARY

HERE = Path(__file__).resolve().parent
CSV_COLUMNS = [
    "query_id",
    "topic",
    "question",
    "expected_action",
    "draft_action",
    "draft",
    "verified_lines",
    "sources",
    "review",
    "review_note",
    "final_action",
    "changed",
    "elapsed_ms",
    "attempts",
    "candidates",
]


def draft_signature(draft):
    fields = ("question", "action", "claims", "evidence", "candidates")
    payload = json.dumps({key: draft[key] for key in fields}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_citations(response, rows):
    candidates = set(response["candidates"])
    if not candidates <= rows.keys() or (response["attempts"] and len(candidates) != 3):
        raise ValueError("Invalid retrieval candidates")
    if response["action"] != "answer":
        if response["claims"] or response["evidence"]:
            raise ValueError("Clarifications and refusals must not cite evidence")
        return
    if not response["claims"] or not response["evidence"]:
        raise ValueError("An answer needs both claims and evidence")
    cited = set()
    for claim in response["claims"]:
        if not claim["refs"] or any(type(i) is not int for i in claim["refs"]):
            raise ValueError("Missing or invalid reference")
        cited.update(claim["refs"])
    if cited != set(range(1, len(response["evidence"]) + 1)):
        raise ValueError("Reference indices do not match the evidence")
    for item in response["evidence"]:
        if item["chunk_id"] not in candidates:
            raise ValueError("Citation outside the retrieved candidates")
        chunk = rows[item["chunk_id"]]
        validate_chunk(chunk, *read_verified_source(chunk["doc_id"]))
        if item != citation_at(chunk, item["line"]):
            raise ValueError("Citation text, location or metadata differs from the source snapshot")


def _review_query(draft, question, review, rows):
    if draft["id"] != question["id"] or draft["question"] != question["question"]:
        raise ValueError(f"Query mismatch at {question['id']}")
    verify_citations(draft, rows)
    final = check_support(draft["question"], draft)
    verify_citations(final, rows)
    unchanged = review.get("signature") == draft_signature(draft)
    points = []
    if "topic" in question:
        status = review["status"] if unchanged else "unreviewed"
        note = (
            review["note"]
            if unchanged
            else "The draft or retrieval results changed. Review required."
        )
        cited = {item["chunk_id"] for item in draft["evidence"]}
        points = [
            dict(name=group["point"], found=bool(cited.intersection(group["any_of"])))
            for group in question["expected"]
        ]
    else:
        status = "matched" if final["action"] == question["expected"] else "mismatch"
        note = review["note"] if unchanged else "Only the final action was evaluated."
    return dict(
        id=draft["id"],
        topic=question.get("topic", "Boundary"),
        status=status,
        note=note,
        points=points,
        expected="answer" if "topic" in question else question["expected"],
        changed=final != draft,
        final_action=final["action"],
        final_text=render_markdown(final),
    )


def audit_run():
    data = json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))
    notes = json.loads((BENCHMARKS / "review.json").read_text(encoding="utf-8"))
    tests = load_questions("test")
    cases = tests + json.loads(BOUNDARY.read_text(encoding="utf-8"))
    rows = {chunk["chunk_id"]: chunk for chunk in load_verified_corpus()}
    if (
        data["corpus"] != CONFIG["corpus"]
        or data["qrels"] != CONFIG["test_sha256"]
        or len(data["trials"]) != len(cases)
    ):
        raise ValueError("Corpus or evaluation set has changed")
    checks = [
        _review_query(draft, question, notes.get(draft["id"], {}), rows)
        for draft, question in zip(data["trials"], cases, strict=True)
    ]
    ordinary, boundary = checks[: len(tests)], checks[len(tests) :]
    drafts = data["trials"][: len(tests)]
    totals = dict(
        questions=len(tests),
        answers=sum(d["action"] == "answer" for d in drafts),
        verified_lines=sum(len(d["evidence"]) for d in drafts),
        covered=sum(p["found"] for check in ordinary for p in check["points"]),
        points=sum(len(check["points"]) for check in ordinary),
        passed=sum(check["status"] == "supported" for check in ordinary),
        pending=sum(check["status"] == "unreviewed" for check in ordinary),
        final_answers=sum(check["final_action"] == "answer" for check in ordinary),
        boundary_hit=sum(check["status"] == "matched" for check in boundary),
        boundary_count=len(boundary),
        median_ms=round(median(d["ms"] for d in drafts), 1),
    )
    return data, dict(summary=totals, checks=checks)


def _format_draft(draft):
    claims = [
        claim["text"] + " " + "".join(f"[{index}]" for index in claim["refs"])
        for claim in draft["claims"]
    ]
    return "\n".join(claims) or draft.get("message", "")


def _render_case(draft, review, writer):
    citations, sources = [], []
    original = _format_draft(draft)
    response = gloss(" ".join(c["text"] for c in draft["claims"]) or draft.get("message", ""))
    heading = gloss(draft["question"])
    review = gloss(review)
    for position, item in enumerate(draft["evidence"], 1):
        label = f"[{position}] {' › '.join(gloss(item['path']))} · L{item['line']}"
        citations.append(
            f'<div class="citation"><a target="_blank" rel="noopener noreferrer" '
            f'href="{escape(item["url"])}">{escape(label)}</a>'
            f"<small>{escape(item['updated_at'] or 'Undated')} · {escape(item['chunk_id'])}</small>"
            f'<details><summary>Original passage</summary><pre lang="zh-CN">{escape(item["quote"])}</pre></details></div>'
        )
        sources.append(f"{label} {item['url']}")
    status = escape(review["status"].capitalize())
    boundary = not review["points"]
    topic = "Boundary" if boundary else review["topic"]
    candidates = " / ".join(draft["candidates"])
    summary = response
    writer.writerow(
        [
            draft["id"],
            topic,
            heading,
            review["expected"],
            draft["action"],
            summary,
            len(citations),
            "\n".join(sources),
            status,
            review["note"],
            review["final_action"],
            int(review["changed"]),
            draft["ms"],
            draft["attempts"],
            candidates,
        ]
    )
    issue = review["status"] in ("revise", "mismatch", "unreviewed", "abstained")
    category = "edge" if boundary else "issue" if issue else "ok"
    if boundary:
        requirements = f"Expected {review['expected']} · Observed {review['final_action']}"
    else:
        requirements = "".join(
            f"<span>{'✓' if point['found'] else '×'} <span>{escape(point['name'])}</span></span>"
            for point in review["points"]
        )
    evidence_html = "<h3>Source lines</h3>" + "".join(citations) if citations else ""
    change = ""
    if review["changed"]:
        change = f'<h3>After checks</h3><p>{escape(review["final_action"].capitalize())}</p><details><summary>Original decision</summary><pre lang="zh-CN">{escape(review["final_text"])}</pre></details>'
    return f"""
    <details data-tag="{category}">
      <summary>
        <b class="id">{escape(draft["id"])}</b>
        <span class="question">{escape(heading)}</span>
        <em class="{"issue" if issue else ""}">{status}</em>
      </summary>
      <section>
        <div class="flex meta">
          <span>{escape(topic)} · {draft["ms"]:,.1f} ms</span>
          <span>Draft: {draft["action"]} &nbsp; → &nbsp; Final: {review["final_action"]}</span>
        </div>
        <p class="review">{escape(review["note"])}</p>
        <div class="requirements">{requirements}</div>
        {evidence_html}
        <h3>Draft translation</h3><pre>{escape(summary)}</pre>
        <details><summary>Original draft and citation numbers</summary><pre lang="zh-CN">{escape(original)}</pre></details>{change}
        <small>Retrieved chunks &nbsp; {escape(candidates) or "None · rule-based action"}</small>
      </section>
    </details>"""


def _render_metrics(totals):
    metrics = [
        ("Drafts", "answers", "questions", "Answerable queries"),
        ("Evidence coverage", "covered", "points", "Required evidence points"),
        ("Answer support", "passed", "answers", "Fully supported drafts"),
        ("Boundary actions", "boundary_hit", "boundary_count", "Expected actions matched"),
    ]
    blocks = []
    for name, numerator, denominator, caption in metrics:
        value, total = totals[numerator], totals[denominator]
        ratio = value / total if total else 0
        blocks.append(
            f"<div><span>{name}</span><strong>{value} <i>/ {total}</i></strong>"
            f'<div class="track" style="--share:{ratio:.4%}"></div><small>{caption}</small></div>'
        )
    return "".join(blocks)


def write_citation_report():
    data, checks = audit_run()
    write_json(RESULTS / "checks.json", checks)
    with (RESULTS / "citations.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        cases = "".join(
            _render_case(draft, review, writer)
            for draft, review in zip(data["trials"], checks["checks"], strict=True)
        )
    totals = checks["summary"]
    header = f"{data['time'][:10]} · {data['model'].split('/')[-1]} · {data['mode'].title()} top {data['k']}"
    note = (
        f"{totals['verified_lines']} cited lines matched the snapshot. "
        f"After checks, {totals['final_answers']} of {totals['questions']} answerable queries "
        f"retained an answer and {totals['questions'] - totals['final_answers']} received a refusal."
    )
    if totals["pending"]:
        note += f" Drafts awaiting a new review: {totals['pending']}."
    template = (HERE / "citations.html").read_text(encoding="utf-8")
    html = (
        template.replace("@@STATS@@", _render_metrics(totals))
        .replace("@@RUN@@", escape(header))
        .replace("@@NOTE@@", escape(note))
        .replace("@@CARDS@@", cases)
    )
    (RESULTS / "citations.html").write_text(
        html.encode("ascii", "xmlcharrefreplace").decode("ascii"), encoding="utf-8"
    )
    print(totals)


if __name__ == "__main__":
    write_citation_report()
