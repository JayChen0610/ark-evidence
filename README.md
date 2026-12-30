<img src="ark_evidence/web/folio.svg" width="166" align="right" alt="A highlighted passage in a stack of documents">

# Ark Evidence

A local assistant for the [Volcengine Ark developer docs](https://docs.volcengine.com/docs/ark?lang=zh). Find a configuration section, check a parameter default, or ask how an API works. Follow each citation to the exact lines that support the answer.

[Retrieval and citations](RETRIEVAL.md) · [Evaluation methods](EVALUATION.md) · [Validation results](results/evaluation/validation-comparison.csv) · [Human review](results/evaluation/review-comparison.csv) · [GitHub Actions](https://github.com/JayChen0610/ark-evidence/actions)

## Explore the results

[Download the repository ZIP](https://github.com/JayChen0610/ark-evidence/archive/refs/heads/main.zip), extract it, and open `results/evaluation/report.html` in a browser. Move the threshold slider to compare errors and refusals. Switch between the first run and the retest to inspect individual answers, or open the calibration section to see where the model and reviewer disagreed. The report works offline without Python or model weights.

| Explore | Files |
| --- | --- |
| How search ranks 430 passages and links back to the source | [Retrieval report](results/retrieval.html) · [Citation audit](results/citations.html) |
| How the assistant resolves ambiguous questions | [Lookup tools](ark_evidence/lookup/catalog.py) · [Parameter catalog](ark_evidence/lookup/fields.py) · [Conversation and fallback](ark_evidence/lookup/runtime.py) |
| How the decision thresholds were selected | [Interactive report](results/evaluation/report.html) · [Threshold sweep](results/evaluation/threshold-sweep.csv) · [Runtime policy](ark_evidence/lookup/policy.json) |
| Why answers failed | [Retrieval](results/evaluation/retrieval-errors.csv) · [Interpretation](results/evaluation/interpretation-errors.csv) · [Expression](results/evaluation/expression-errors.csv) |
| How to score the answers independently | [Blind review](results/evaluation/review.html) · [Anonymized scores](data/benchmarks/review-scores.json) · [Calibration checks](ark_evidence/lookup/calibration.py) |

## Example questions

The source documents, model prompts and benchmark questions are in Chinese. The examples below are English translations. In the local workspace, choose an example to load its original wording or ask a question in Chinese. Answers, verbatim citations and blind review items retain the source language.

| Question | Expected behavior |
| --- | --- |
| Where do I set a temporary environment variable in Windows CMD? | Link to the temporary configuration section under Windows → Command Prompt in the environment variable guide. |
| How do I enable streaming in the Chat API? | Explain that `stream` defaults to `false` and that setting it to `true` enables streaming. |
| How do I set `strict`? | Show all matching fields and let the user select one by number. |
| Can I restrict API key access to weekdays? | Explain that the available permissions guide provides no evidence for a weekday restriction. |

## Results

On 32 retrieval queries across 10 documents, combining dense search with BM25 raised Recall@3 from 87.50% to 92.19%. Reranking reached 95.31% but increased mean retrieval time from 47 ms to 1,143 ms. The default uses hybrid search without reranking.

The question-answering benchmark contains 192 distinct questions, half of them unanswerable from the snapshot. Citation support counts only questions the assistant answered. Correct refusals and false refusals use the unanswerable and answerable subsets, respectively.

| Evaluation | Citation support | Correct refusal | False refusal |
| --- | ---: | ---: | ---: |
| V · independent first run, 48 questions | 19/21 (90.48%) | 24/24 (100%) | 3/24 (12.50%) |
| V · same questions after fixes | 24/24 (100%) | 24/24 (100%) | 0/24 (0%) |
| D, H and F · regression, 144 questions | 70/70 (100%) | 72/72 (100%) | 2/72 (2.78%) |

**Tool reliability.** Across [65 simulated sessions](results/evaluation/tool-replay.csv), 71 of 74 tool calls succeeded (95.95%). Each simulated user asked 1.14 questions on average. The three injected faults counted as failures. When a tool fails or times out, the assistant returns BM25 search results. If it cannot retrieve evidence, it explains that it cannot verify the answer.

**Threshold selection.** Interpretation errors accounted for four of the seven initial failures on H. Raising only the threshold from 0.50 to 0.96 removed those four errors and improved the pass count from 41/48 to 45/48. The model, prompt and candidate answers stayed fixed. A later revision added separate verification for parameter fields and kept their threshold at 0.50.

![Wrong-answer and refusal rates across decision thresholds](results/evaluation/tradeoff.svg)

## Methods and limitations

- A local Qwen3-4B-Instruct model generated and scored answers with separate prompts. The model and a human reviewer agreed on 33 of 36 decisions (91.7%), with 29 shared passes and four shared failures. The sample deliberately includes 12 difficult historical cases.
- The final regression still rejected two answerable questions about the Java dependency name and traffic bursts. The V retest reused questions from the first run. Performance after the fixes remains unverified on new questions.
- Results refer to the [December 22, 2026 snapshot](data/snapshot.json). The repository includes excerpts and source metadata. The [English translations](data/benchmarks/english.json) are for display. JSON Unicode escapes preserve the original text for reproducible scoring. Full documents, weights, caches, logs, secrets and raw review exports stay local.

## Run locally

Use Python 3.12 for the offline checks. Tests that need an unavailable snapshot skip automatically. Install Node.js to include the interactive review and report tests.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6
python -m unittest discover -s tests -v
```

For local inference on an Apple Silicon Mac, install `curl` and continue with the commands below. The initial setup downloads documentation from Volcengine and model files from ModelScope. If the upstream docs have changed, verify the snapshot and citation lines before reproducing the experiments.

```sh
python -m pip install -r requirements-mlx.txt
python -m ark_evidence.corpus fetch
python -m ark_evidence.corpus build
python -m ark_evidence.corpus check
python -m ark_evidence.retrieval.download --runtime
python -m ark_evidence.qa.download
python -m ark_evidence.web --open
```

The workspace listens on `127.0.0.1:18756`. Run `python -m ark_evidence --chat` for an interactive session or `python -m ark_evidence --stats` to inspect local counters. Shell previews display commands without executing them.

The optional legacy CLI flag `--backend ark` sends the question and retrieved excerpts to the remote Ark API and may incur charges. The published evaluations used local inference.
