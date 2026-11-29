# EVALUATION_PROTOCOL — Metrics and Fair Comparison

## 1. Study design

- Catalog: exactly 40 tool records, at least 6 predeclared confusing pairs/groups.
- Dev: exactly 40 requests, used for choices such as `tau`, prompts, and tool-category wording.
- Test: exactly 120 held-out requests, **100 with exactly one valid tool, 20 with no valid tool**.
- Main benchmark: a single synthetic service environment; document how labels were verified and sampling biases.
- Top-k: k=3 and k=5 for retrieval pipelines; B0 sees all 40 tools and **does not have a meaningful Recall@k metric**.
- Freeze official test JSON and hash it before scoring; do not edit test after looking at results without documenting a new evaluation version.

## 2. Correctness definitions

Let `G(q)` be the single gold tool ID or null; `C_k(q)` be the first k retrieved tool IDs; `P(q)` be the final predicted ID or `NONE`.

- **Recall@k** (supported queries only): fraction of `G(q) != null` requests for which `G(q) in C_k(q)`. Denominator is number of **supported** requests, not 120.
- **Final selection accuracy** (all queries): fraction for which `P(q) == G(q)`, treating `NONE` as null. Report a supported-only selection accuracy as a secondary diagnostic if helpful.
- **No-tool Precision:** `TP_none / (TP_none + FP_none)`; positive means predicting `NONE` correctly. If there are no `NONE` predictions, report 0 with definition noted, not NaN hidden.
- **No-tool Recall:** `TP_none / (TP_none + FN_none)`; positive means true no-tool query recognized. The main test has 20 such examples.
- **No-tool F1:** optional harmonic mean of no-tool precision/recall; always show precision and recall individually.
- **Candidate tokens.** Encode the serialized candidate JSON array in isolation with the pinned DeepSeek-V4.1-Flash-1017 tokenizer and special tokens disabled. B0 counts all 40 candidates. Record the tokenizer revision and SHA-256.
- **API input and output tokens.** Use DeepSeek's original `usage.prompt_tokens` and `usage.completion_tokens` fields for the entire request. Keep these measurements distinct from candidate-array tokens, and count identical local response reuses once for API-attempt accounting.
- **Model calls:** count LLM calls per request across routing, verification, selection, and retries. Embedding encoder passes do not count as LLM calls but report computation separately if material. Measure total tokens and latency as optional secondary metrics.
- **Stage attribution:** If `G(q)` is not in candidates, this is a retrieval/routing miss; if gold was in candidates but model picks wrong, this is a selection failure. If no tool applies but model picks one, false positive tool assignment.
- **Invalid output:** any tool ID outside candidates (or improperly formatted response), unless the method deliberately permits all-catalog output. Log as invalid and count incorrect; never silently recast into gold.

## 3. Experimental controls

1. Use the **same final selector** with same pretrained model, prompt skeleton, decoding settings, stop conditions, response schema, deterministic candidate order/tie policy across B0/B1/B2/M1/M2; only candidate set changes. For M3 the intended input enrichment is an explicit treatment variable.
2. Provide a tool ID + name + description in a consistent serialization. Don't leak `gold_tool_id`, `difficulty` or expected category into the model prompt.
3. No LLM-generated test queries that are near-identical paraphrases of dev templates. Report generation/annotation process.
4. No real-model test-set reruns for iterative optimization. Tune only on dev. If repeated stochastic runs are needed for a stability check, predeclare runs and report them transparently.
5. Fix random seeds; log model revision/endpoint, sampling temperature, source commit, tool description snapshot/hash, embedding model, routes/thresholds, dates and environment.
6. Save per-request results including candidate IDs/scores, gold, prediction, route reason, fallback flag, token counts, calls, errors, raw sanitized model response if policy allows. Cache only under a key of query+tools+config+model+prompt version.
7. Separate **unit-test mock** runs from any scientific comparison. Do not describe synthetic or example accuracy numbers as empirical findings.
8. If enriching descriptions for M3, the enriched descriptions may increase token usage. Quantify that and, resources permitting, add B2+enriched-descriptions as a control to distinguish the benefit of capability information from a routing improvement.
9. Do not execute tools. The outcome is correct tool selection / abstention, not successful real-world task completion.

## 4. Confidence-margin routing

Recommended implementation:

- Embed query once and embed category prototypes/descriptions offline; cosine scores `s1 >= s2`.
- `margin = s1 - s2` is **not calibrated probability**.
- M1: always search within top-scoring category (with documented insufficient-candidate behavior).
- M2: if `margin < tau`, fallback to whole catalog; otherwise search predicted category.
- Choose `tau` from a small predeclared grid on dev, e.g. `[0.00, 0.03, 0.06, 0.10, 0.15]` if cosines are normalized. Report full dev sensitivity table; do not tune against test.
- Record fallback percentage and wrong high-confidence category cases; threshold sensitivity is a study result, not an automatic win.

## 5. Data-validation invariants (automated)

- Tool count 40 and unique IDs; each tool has `id`, `name`, `description`, `category`; `applicable_when` / `not_applicable_when` strings if present.
- At least six groups, each >=2 valid unique tool IDs; group IDs unique; overlaps allowed only if explicitly documented.
- Dev IDs unique; test IDs unique; no overlap in IDs or normalized exact query text; warn for near-duplicates.
- 40 dev; 120 test; exactly 20 unsupported test; all supported gold IDs exist in catalog; unsupported gold ID must be null.
- For supported query `gold_category == tool[gold_tool_id].category`, if `gold_category` is stored.
- Queries are single-intent by human labeling policy, or excluded/reworked.
- Evaluation set is marked pending until human-reviewed; tests use synthetic fixtures of other sizes via a `--fixture-mode` or unit validators with count checks disabled explicitly.

## 6. Minimal output artifacts

```text
results/<run_id>/
  config.json
  data_hashes.json
  predictions.jsonl
  aggregate_metrics.csv
  per_difficulty_metrics.csv
  errors.csv
  figures/
    method_comparison.png
    accuracy_vs_input_tokens.png
    fallback_threshold_sensitivity.png
```

Example prediction record keys:
`query_id`, `method`, `k`, `gold_tool_id`, `predicted_tool_id`, `retrieved_tool_ids`, `scores`, `predicted_category`, `margin`, `fallback`, `fallback_reason`, `candidate_tokens`, `total_prompt_tokens`, `total_completion_tokens`, `llm_calls`, `latency_ms`, `error_type`, `model_config_hash`.

## 7. Acceptance criteria for final report

- B0/B1/B2 and category-routing improvement tested on the **same** 120 queries with fixed model/settings and explicit k values.
- Every claim supported by saved per-query runs; report uncertainty and limitations. Optional paired bootstrap CIs may strengthen analysis but avoid overclaiming from only 120 examples.
- Final tables distinguish retrieval-stage failures from final selection errors and no-tool failures.
- At least one clear ablation and five representative manually checked error cases.
- A reader can rerun the experiment from README without guessing data versions or model/prompt settings.
