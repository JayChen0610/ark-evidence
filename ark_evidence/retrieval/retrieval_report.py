"""Build the offline retrieval report and its per-query CSV export."""

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path
from statistics import mean

from ark_evidence.english import gloss

from .metrics import (
    CONFIG,
    RESULTS,
    encoder_result_path,
    load_questions,
    load_verified_corpus,
    select_encoder,
)

STRATEGIES = {"dense": "Dense", "hybrid": "Hybrid", "rerank": "Reranked"}
CSV_COLUMNS = [
    "split",
    "query_id",
    "topic",
    "question",
    "method",
    "evidence_requirements",
    "first_ranks",
    "recall_at_3",
    "hit_at_3",
    "complete_at_3",
    "mean_ms",
    "chunk_1",
    "chunk_2",
    "chunk_3",
]


def _percent(value):
    rounded = (Decimal(str(value)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return f"{rounded}%"


def _load_experiments():
    selection = [
        json.loads((encoder_result_path(i)).read_text(encoding="utf-8"))
        for i in range(len(CONFIG["models"]))
    ]
    comparison = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    replay = json.loads((RESULTS / "fusion_latency.json").read_text(encoding="utf-8"))
    matrix = comparison["matrix_sha256"]
    if select_encoder(selection)["matrix_sha256"] != matrix or replay["matrix_sha256"] != matrix:
        raise ValueError("The retrieval experiments reference different embedding matrices.")
    models = {run["repo"].split("/")[-1]: run for run in selection}
    strategies = {
        label: dict(summary=comparison["summaries"][key], trials=comparison["trials"][key])
        for key, label in STRATEGIES.items()
    }
    return models, strategies, comparison, replay


def _render_rankings(trial, relevant_ids, name, documents):
    ranks = " / ".join(str(rank) if rank else "—" for rank in trial["ranks"])
    links = []
    for chunk_id in trial["ranking"][:3]:
        doc = documents[chunk_id]
        title = " › ".join(gloss(doc["title_path"]))
        lines = ", ".join(
            f"{start}–{end}" if start != end else str(start) for start, end in doc["source_spans"]
        )
        match = (
            '<span class="match" aria-label="Relevant">✓</span> '
            if chunk_id in relevant_ids
            else ""
        )
        links.append(
            f'<li>{match}<a href="{escape(doc["source_url"])}" '
            f'target="_blank" rel="noopener noreferrer">{escape(title)}</a>'
            f"<small>L{lines} · {escape(chunk_id[-12:])}</small></li>"
        )
    return (
        f'<div class="ranking"><b>{escape(name)}</b><small>First ranks &nbsp; {ranks}</small>'
        f"<ol>{''.join(links)}</ol></div>"
    )


def _render_table(runs, selection, query_count):
    columns = [
        "Encoder" if selection else "Method",
        "Recall@3",
        "Any hit",
        "Complete",
        "Mean, ms",
        "P95, ms",
    ]
    columns.extend(["Index, s", "RSS, MiB"] if selection else ["Δ recall, pp"])
    header = "".join(f'<th scope="col">{label}</th>' for label in columns)
    best = max(run["summary"]["recall3"] for run in runs.values())
    previous = None
    rows = []
    for label, run in runs.items():
        metrics = run["summary"]
        recall = metrics["recall3"]
        values = [
            f'<strong>{_percent(recall)}</strong><i style="--share:{recall:.4%}"></i>',
            f"{round(query_count * metrics['hit3'])}/{query_count}",
            f"{round(query_count * metrics['full3'])}/{query_count}",
            f"{metrics['mean_ms']:,.2f}",
            f"{metrics['p95_ms']:,.2f}",
        ]
        if selection:
            values.extend([f"{run['index_seconds']:.2f}", f"{run['peak_rss_mib']:,.0f}"])
        else:
            values.append(
                "Baseline"
                if previous is None
                else f"{(recall - previous) * 100:+.4f}".rstrip("0").rstrip(".")
            )
        previous = recall
        cells = "".join(
            f'<td data-heading="{column}">{value}</td>'
            for column, value in zip(columns[1:], values, strict=True)
        )
        style = ' class="best"' if recall == best else ""
        rows.append(f'<tr{style}><th scope="row">{escape(label)}</th>{cells}</tr>')
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _render_query(question, runs, index, writer, split, documents):
    trials = {label: run["trials"][index] for label, run in runs.items()}
    if any(t["id"] != question["id"] for t in trials.values()):
        raise ValueError(f"Query mismatch at {question['id']}")
    groups = question["expected"]
    relevant = {chunk_id for group in groups for chunk_id in group["any_of"]}
    complete = int(all(t["full3"] for t in trials.values()))
    requirements = []
    for position, group in enumerate(groups, 1):
        ids = " / ".join(group["any_of"])
        requirements.append(
            f"<div><b>Evidence {position}</b> &nbsp; <span>{escape(group['point'])}</span>"
            f"<small>{escape(ids)}</small></div>"
        )
    tags, rankings = [], []
    for name, trial in trials.items():
        score = trial["recall3"]
        tone = "full" if score == 1 else "partial" if score else "missing"
        tags.append(f'<em title="{escape(name)}" class="{tone}">{score:.0%}</em>')
        rankings.append(_render_rankings(trial, relevant, name, documents))
        writer.writerow(
            [
                split,
                question["id"],
                question["topic"],
                question["question"],
                name,
                " / ".join(g["point"] for g in groups),
                " / ".join(str(rank) if rank else "NA" for rank in trial["ranks"]),
                score,
                trial["hit3"],
                trial["full3"],
                round(mean(trial["times_ms"]), 3),
                *trial["ranking"][:3],
            ]
        )
    return (
        f'<details data-complete="{complete}"><summary>'
        f'<span><b class="id">{escape(question["id"])}</b> <small>{escape(question["topic"])}</small></span>'
        f'<span class="question">{escape(question["question"])}</span>'
        f'<span class="scores">{"".join(tags)}</span></summary>'
        f'<div class="answer">{"".join(requirements)}<div class="grid">{"".join(rankings)}</div></div></details>'
    )


def _render_experiment(split, runs, description, note, writer, documents):
    questions = gloss(load_questions(split))
    selection = split == "selection"
    title = "Encoder selection" if selection else "Retrieval strategies"
    rows = "".join(
        _render_query(question, runs, index, writer, split, documents)
        for index, question in enumerate(questions)
    )
    count = len(questions)
    requirements = sum(len(q["expected"]) for q in questions)
    labels = " &nbsp; / &nbsp; ".join(escape(name) for name in runs)
    return f"""
    <section id="{split}">
      <div class="intro flex">
        <h2>{title}</h2>
        <span class="label number">{count} queries &nbsp; · &nbsp; {requirements} requirements</span>
      </div>
      <p class="description">{description}</p>
      {_render_table(runs, selection, count)}
      <p class="meta note">{note}</p>
      <div class="controls flex">
        <h3>Query analysis</h3>
        <label><input type="checkbox" class="filter"> Incomplete results only</label>
        <input type="search" placeholder="Find a query or field" aria-label="Search {title}">
      </div>
      <div class="flex meta">
        <span>Recall@3 &nbsp; {labels}</span>
        <span class="count" role="status">{count} of {count}</span>
      </div>
      <div class="results">{rows}</div>
    </section>"""


def write_retrieval_report():
    documents = {row["chunk_id"]: row for row in load_verified_corpus()}
    template = (Path(__file__).with_name("retrieval.html")).read_text(encoding="utf-8")
    models, strategies, comparison, replay = _load_experiments()
    encoder = escape(comparison["encoder"].split("/")[-1])
    reranker = escape(comparison["reranker"].split("/")[-1])
    with (RESULTS / "queries.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        selection = _render_experiment(
            "selection",
            models,
            "Each encoder ran separately on the same corpus. The highest mean Recall@3 wins. Queries and headings are translated for display.",
            "Index time excludes model loading and disk writes. RSS is the peak memory of each process.",
            writer,
            documents,
        )
        test = _render_experiment(
            "test",
            strategies,
            f"{encoder} encodes the test queries. Hybrid fuses dense and BM25 ranks. "
            f"{reranker} rescores the top {CONFIG['rerank_depth']} fused candidates.",
            f"Δ compares adjacent methods in percentage points. With fixed dense candidates, BM25 and "
            f"fusion added {replay['mean_ms']:.3f} ms on average. Reranking alone averaged "
            f"{comparison['rerank_only']['mean_ms']:,.1f} ms.",
            writer,
            documents,
        )
    html = (
        template.replace("<!-- corpus -->", str(len(documents)))
        .replace("<!-- repeats -->", str(CONFIG["repeats"]))
        .replace("<!-- content -->", selection + test)
    )
    (RESULTS / "retrieval.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    write_retrieval_report()
