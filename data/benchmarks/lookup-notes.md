# Section lookup, parameter lookup and general questions

[lookup.json](lookup.json) contains 96 simulated requests grounded in 430 passages from the [December 22, 2026 snapshot](../snapshot.json) of 10 documents. A refusal label means the snapshot lacks evidence for the specific claim. The product may still support the feature.

## Split design

The first 24 questions in each split have documented answers. The last 24 require a refusal. Each task contributes eight questions to each half. The development split supported prompt comparisons, threshold selection and error analysis. We examined the holdout after fixing the initial policy.

| Task | Development, answer | Development, refuse | Holdout, answer | Holdout, refuse |
| --- | --- | --- | --- | --- |
| Section lookup | D01–08 | D25–32 | H01–08 | H25–32 |
| Parameter lookup | D09–16 | D33–40 | H09–16 | H33–40 |
| General questions | D17–24 | D41–48 | H17–24 | H41–48 |

AI generated the questions and reference judgments from the local documents and passages before collecting assistant outputs. The 96 questions are distinct. The development set accepts 29 evidence passages and the holdout accepts 30, with no overlap. Both sets use the same documents and share some evidence with the retrieval benchmark. During review, check whether each passage applies to the precise interface or model in the question.

## Reading the labels

| Field | Meaning |
| --- | --- |
| `question` | The only value sent to the live assistant. JSON Unicode escapes preserve the original Chinese input. |
| `split`, `route`, `expected` | Dataset split, intended task and expected action (answer or refuse). |
| `gold` | Alternative evidence passage IDs. One match counts as a retrieval hit. For unanswerable questions the list is empty. |
| `point`, `category` | The expected answer or reason to decline, plus a category for analysis. |

For citation review, compare every claim with the exact lines cited and the reference point. Finding the right section alone is insufficient. Distinguish general defaults, model-specific defaults and example values. If a valid passage is missing from the accepted list, preserve the original score and record the additional evidence separately.

The 48 unanswerable questions cover invented features (8), invented fields (8), unsupported conditions (6), undisclosed information (6), unrelated topics (6), wrong interfaces (4), live data (4), other products (3), regional restrictions (2) and environment restrictions (1).

D39 asks for a byte limit on one stop sequence. A limit on the number of sequences answers a different question. H37 asks how many token IDs a request can contain. A range of bias values provides no evidence for that count. Answering either question with the related fact counts as an error.

## Data checks

Validation covers file hashes, line counts, passage IDs, source URLs, line ranges, question uniqueness and class balance. Most general questions can be answered from one passage. Missing details, multiple matches and injected failures are tested in a separate [tool replay](../../results/evaluation/tool-replay.csv) so the expected action remains unambiguous here.

With 24 positive and 24 negative cases per split, one decision changes the relevant rate by about 4.17 percentage points. Meeting the refusal targets on H requires at least 22 explicit refusals on unanswerable questions and at most two false refusals on answerable ones.

| Artifact | Identifier |
| --- | --- |
| Original UTF-8 question file, SHA-256 before JSON escaping | `efe20237f88d6a40beb6bfffd4d96446d36b41200f6157dd118a6989e43de2d2` |
| Passage fingerprint | `87faa8ad70b616d54a1c107d4c5dd7aa2fa4c4d8051139d22a28baef6ed45816` |
