# Ark Evidence · Lookup and evaluation

[Interactive report](results/evaluation/report.html) · [Calibration](results/evaluation/report.html#calibration) · [Review decisions](results/evaluation/review-comparison.csv) · [Case details](results/evaluation/case-details.csv) · [Retrieval study](RETRIEVAL.md)

Ark Evidence combines two read-only lookup tools with hybrid search. Each answer links back to its source. All reported scores refer to 430 passages from 10 Markdown documents captured on December 22, 2026. To explore the results without a model, open the downloaded HTML report or the [blind review workspace](results/evaluation/review.html) in a browser.

## Try a lookup

Follow the [setup instructions](README.md#run-locally) first. The web app and CLI share the same decision policy. The model loads on demand, so the first query may take longer. Never enter a real API key.

The web examples load original Chinese queries with English descriptions. Choose **Multiple matches** to disambiguate `strict` by number. Choose **Missing field** and follow up with `stream` to supply a missing parameter.

The CLI commands below read two benchmark questions from disk. D02 asks where to set a session variable in Windows CMD. D09 asks how to enable Chat API streaming and what the default is.

```sh
python -m ark_evidence.web --open
```

In another terminal with the same environment active, run the following from the project root.

```sh
example_question() {
  python -c 'import sys; from ark_evidence.lookup.experiment import questions; print(next(q["question"] for q in questions("dev") if q["id"] == sys.argv[1]))' "$1"
}
python -m ark_evidence "$(example_question D02)"
python -m ark_evidence "$(example_question D09)" --json
python -m ark_evidence --chat
python -m ark_evidence --stats
```

## Request flow

| Component | Behavior |
| --- | --- |
| [Section and parameter lookup](ark_evidence/lookup/catalog.py) | `route` classifies the request. `lookup` takes a question, tool name and optional selection. A section result includes `section` and `url`. Parameter results add `parameter` and `default`. Each claim references entries in `evidence` by a one-based index. |
| [Parameter catalog](ark_evidence/lookup/fields.py) | Covers 70 fields with usage notes, conditions and source lines. Distinguishes missing defaults, model-specific defaults, example values and explicit `null` values. |
| [Routing and fallback](ark_evidence/lookup/runtime.py) | Screens sensitive inputs before lookup. Allows four concurrent tool workers with a 700 ms deadline per call. Timeouts, exceptions, saturation and invalid results trigger BM25 search. If search also fails, the assistant declines to answer. General questions use the top three passages from dense retrieval and BM25. |
| [Evidence verification](ark_evidence/lookup/quality.py) | Prompt A provides the baseline. B adds scope and refusal instructions. The verifier scores the first-token logit gap with `sigmoid((Y - N) / 4)`. The score ranks candidates without estimating accuracy. Parameter checks allow a supported statement that the docs omit a default. |
| [Decision policy](ark_evidence/lookup/policy.json) | Uses A with thresholds of 0.96 for sections and general questions and 0.50 for parameters. The assistant asks for missing fields and checks candidate relevance before offering choices. Below the threshold, it discards the draft and refuses. |
| [Local server](ark_evidence/web/__main__.py) | `POST /ask` accepts `question`, an optional anonymous `user` and the `session` from a clarification. Continuation tokens expire after 15 minutes or one use. `GET /stats` returns local counters. |

### Local measurements and privacy

The event log at `.runtime/events.jsonl` records timestamps, hashed user identifiers, sessions, turns, routes, actions, statuses, fallbacks and elapsed times. Question text stays in memory for follow-ups and never enters this log. A browser profile with persistent storage counts as one user. Each CLI process counts as a separate user.

The dashboard divides total questions by distinct users and reports turns per session separately. Shell previews through the configuration form are excluded. When there are no tool calls, the success rate is undefined. Simulated replays use separate logs.

## Reproduce the results

Exact reproduction requires source files and passages matching [the snapshot](data/snapshot.json). Without them, the archived report, anonymized scores and snapshot-independent tests remain available. Use a separate checkout for reruns because these commands overwrite generated files.

```sh
python -m ark_evidence.corpus check
python -m unittest discover -s tests -v
python -m ark_evidence.lookup.measure
python -m ark_evidence.lookup.report
```

The first replay below uses a fixed verification score to isolate tool execution. The second enables the local model. The third command reruns the frozen policy across all four splits. Model inference uses the local GPU.

```sh
python -m ark_evidence.lookup.replay
python -m ark_evidence.lookup.replay --model
python -m ark_evidence.lookup.final_run dev test blind acceptance
python -m ark_evidence.lookup.report
```

Offline experiments cache identical inputs, prompts and model outputs under `.bench-cache/evaluation`. Start with an empty cache after changing generation logic. Cache timings do not estimate live latency. Interactive requests and model-enabled tool replays bypass the answer cache. The [model replay](results/evaluation/replay-model.json) records each question, injected fault and action check.

## Experiment design

Each split has 48 distinct questions, evenly divided between answerable and unanswerable requests. Each half includes eight section lookups, eight parameter queries and eight general questions. AI generated the questions and reference labels from the snapshot. Results describe this corpus and cannot establish performance on new documents or live traffic.

1. **Development (D).** Compare ordinary retrieval with both tool-enabled prompts on [the development set](data/benchmarks/lookup.json). Sweep 19 thresholds for each prompt. Prioritize at least 95% citation support, at least 90% correct refusals and at most 10% false refusals. Break ties by more passes, fewer wrong answers, fewer false refusals, proximity to 0.50 and finally prompt A. Only 18 questions per prompt reached generation. The rest went through lookup or input checks.
2. **First holdout (H).** The first run had four interpretation errors, two expression errors and one retrieval error. Holding the candidates, model and prompt fixed, a threshold change alone raised the pass count from 41/48 to 45/48. On the combined 96 D and H questions, 0.96 and 0.97 tied. We selected 0.96. The curve shows this single-threshold comparison before later routing and field verification changes.
3. **Blind split (F).** Three of [48 new questions](data/benchmarks/blind.json) failed on the first run. Fixes covered synonyms for deletion, evidence for automated actions and unknown field paths. Later D, H and F results count as regression tests on 144 seen questions. Archived candidate and judge files retain the original prompts and outputs. The catalog patches in `results/evaluation/` record earlier lookup logic.
4. **Validation (V).** The [validation questions](data/benchmarks/acceptance.json) played no part in threshold selection. All 48 questions differ from the previous 144, although 12 of the 24 positive cases share an evidence passage with an earlier question. The [independent first run](results/evaluation/acceptance-A-3-initial.json) passed 43/48. Citations supported 19/21 answers, all 24 unanswerable questions received refusals, and the assistant wrongly declined 3/24 answerable questions. Changes to document, identifier and subsection search and combined usage/default requests brought the [same-question retest](results/evaluation/acceptance-A-3-final.json) to 48/48. The revised system still needs an independent test on fresh questions.

### Metrics and failure analysis

| Metric | Numerator | Denominator |
| --- | --- | --- |
| Wrong-answer rate | Incorrect substantive answers | All questions |
| Refusal rate | Explicit refusals | All questions |
| Citation support | Answers with intact citations, an accepted source and a positive support judgment | Substantive answers |
| Correct refusal rate | Explicit refusals on questions outside the snapshot | Unanswerable questions |
| False refusal rate | Refusals or clarification requests on answerable questions | Answerable questions |

Each question counts once, regardless of how many lines it cites. A genuine quotation about a related subject cannot support an answer to an uncovered question. Only an explicit refusal passes that case.

Failure tables record one primary cause per case and run. [Retrieval](results/evaluation/retrieval-errors.csv) covers missing candidates or routing misses. [Interpretation](results/evaluation/interpretation-errors.csv) covers mishandled conditions and answers to a different question. [Expression](results/evaluation/expression-errors.csv) covers citation formatting or field validation failures when evidence was available. Repeated runs of one question are correlated.

Generation, verification and grading used separate prompts with the same local Qwen3-4B-Instruct-2507 4-bit model, which can introduce shared biases. The judge sees citations and reference points. Generation and verification have no access to the labels. Raw scores and rule-based checks remain separate to preserve the original decisions.

## Human review and calibration

Batch `2773dd84` contains 36 completed reviews. The sample includes 12 answerable and 12 unanswerable cases from the V retest, all ten H and F first-run failures and two false refusals from the retrieval baseline. Agreement reached 24/24 on V and 9/12 on the older cases, or 33/36 (91.7%) overall. This deliberately difficult sample measures grading agreement only.

| Model decision | Human pass | Human fail |
| --- | ---: | ---: |
| Pass | 29 | 0 |
| Fail | 3 | 4 |

The human passed F25, H25 and H37 while the model failed them. The first two cases test whether the permissions guide documents a specific condition. H37 distinguishes an unspecified limit from an unlimited value. The final assistant declined all three requests.

A separate check compared expected and observed actions for shared passes. It found five earlier false refusals. D02, D16 and H03 passed after the fixes. H17 and H20 remain false refusals. This offline check leaves both sets of scores and the runtime thresholds unchanged.

### Verify or import review decisions

The [report builder](ark_evidence/lookup/report.py) reconstructs the comparison from [anonymized scores](data/benchmarks/review-scores.json). It hashes the same compact JSON as the browser with SHA-256 and verifies case IDs, individual scores and both directions of disagreement. A batch or summary mismatch stops the build. For a new experiment, archive and remove the previous score record in a separate checkout before collecting new reviews.

The [blind review workspace](results/evaluation/review.html) starts without published decisions in a new browser. It presents the original material so that the reviewer can compare answers with verbatim evidence. The published JSON retains Unicode escapes for source-language text. English summaries in the report are for readers and do not affect grading.

If you have the original browser export, the importer verifies its schema and timestamps before rebuilding the report. It stops if a different score record already exists. The public record contains only the batch fingerprint, export digest, case IDs, scores and aggregate counts.

```sh
python -m ark_evidence.lookup.calibration "/path/to/review-export.json"
python -m ark_evidence.lookup.report
```
