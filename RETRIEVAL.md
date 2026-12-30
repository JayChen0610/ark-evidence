<img src="ark_evidence/web/folio.svg" width="205" align="right" alt="A highlighted source passage">

# Ark Evidence · Retrieval and citations

This page describes the retrieval baseline. For the current assistant, see the [project overview](README.md) and [lookup evaluation](EVALUATION.md).

The retrieval study uses [Volcengine Ark](https://docs.volcengine.com/docs/ark?lang=zh) developer documentation. The assistant answers in Chinese, cites exact Markdown lines and previews shell configuration without running commands.

[Retrieval benchmarks](results/retrieval.html) · [Citation audit](results/citations.html) · [Evaluation protocol](data/benchmarks/protocol.json)

Start with the [results](#results) below. To inspect individual queries, download both HTML reports and open them in a browser. No model weights or Python installation are needed to read the reports.

## Results

The corpus contains 430 passages from 10 documents. A separate 16-query split selected Qwen3-Embedding-0.6B over BGE-M3 and BGE-small-zh-v1.5. The comparison below uses 32 queries with 40 required evidence groups.

| Retrieval | Recall@3 | Complete queries | Mean latency |
| --- | ---: | ---: | ---: |
| Dense | 87.50% | 27/32 | 54.00 ms |
| Dense + BM25 (RRF) | 92.19% | 28/32 | 47.03 ms |
| RRF + cross-encoder | 95.31% | 30/32 | 1,143.07 ms |

Recall@3 is the mean fraction of required evidence groups covered per query. Timings measure retrieval on an Apple M5 after warm-up. Hybrid retrieval is the default. Reranking the first ten candidates recovered complete evidence for two more queries at about 1.1 s additional mean latency.

The model drafted answers for 30 of 32 queries. All 76 cited lines matched the source snapshot, but only 24 drafts had evidence for every key claim. Correcting one citation and blocking five drafts left 25 answers and seven abstentions. On eight separate boundary cases, the assistant asked for clarification four times and refused four times, as expected.

## Methods and limitations

The default pipeline combines dense and BM25 rankings using reciprocal rank fusion. The optional cross-encoder reranks the top ten candidates. The assistant shows the source passages before the answer so readers can check each claim.

Development and citation review used AI assistance. The [review records](data/benchmarks/review.json) distinguish a verbatim match from evidence that supports a claim. This baseline has no independent human review. The [calibration sample](EVALUATION.md#human-review-and-calibration) covers a separate experiment. The follow-up checks reused the same 32 queries, so the final answer count does not measure performance on unseen questions.

## Run locally

Use Python 3.12, `curl` and Apple Silicon for the MLX workspace. Run from the repository root. Setup downloads public documents and pinned model files from ModelScope. The first question builds a local index.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mlx.txt
python -m ark_evidence.corpus fetch
python -m ark_evidence.corpus build
python -m ark_evidence.corpus check
python -m ark_evidence.retrieval.download --runtime
python -m ark_evidence.qa.download
python -m ark_evidence.web --open
```

The current workspace listens on `127.0.0.1:18756`. The web UI uses local inference only. The CLI also supports retrieval on CPU with `requirements.txt` and the runtime encoder. Configuration preview needs only the corpus and Python standard library. The first example loads query T10, which asks how to recognize the final server-sent event in a streaming Chat response.

```sh
query=$(python -c 'from ark_evidence.retrieval.metrics import load_questions; print(next(q["question"] for q in load_questions("test") if q["id"] == "T10"))')
python -m ark_evidence "$query" --device mps
python -m ark_evidence.retrieval.search "RequestBurstTooFast" --device cpu
python -m ark_evidence --preview --platform macOS --shell Zsh --scope session
```

Optional `--backend ark` sends the query and retrieved excerpts to the [Ark Chat API](https://docs.volcengine.com/docs/ark/chat-api?lang=zh) and may incur charges. Set `ARK_API_KEY` and `ARK_MODEL` in the process environment. This adapter has mock coverage only.

## Reproduce the study

[Snapshot metadata](data/snapshot.json) records source URLs, dates and hashes. The chunker keeps heading paths, table headers, code blocks and source spans. The live index follows the current corpus. The frozen experiments require matching passage IDs and question hashes. Configuration previews also require the recorded guide revision. Upstream edits may prevent exact reproduction. Raw snapshots and weights are excluded.

The following commands regenerate the experiment artifacts in `results/`. Use a separate checkout to retain the archived runs. Changed drafts require a new [review](data/benchmarks/review.json).

```sh
python -m ark_evidence.retrieval.download
python -m ark_evidence.retrieval.benchmark --device mps
python -m ark_evidence.qa.evaluate --device mps
python -m ark_evidence.qa.citation_report
python -m ark_evidence.qa.rerank_abstentions --device mps
python -m ark_evidence.qa.evaluate_config
```

Run `python -m unittest discover -s tests -v` for offline checks. Tests needing local snapshots or optional packages skip when unavailable. The test suite never calls a paid API.
