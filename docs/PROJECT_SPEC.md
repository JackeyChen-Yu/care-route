# PROJECT_SPEC — CARE-Route (XJ09)

The original specification below describes the benchmark and its original file layout. The runnable project stores the catalog and both query splits in `data/benchmark_v1.json`. See `README.md` for current commands.

## A. Background and goal

Original course topic: **XJ09 — Tool Retrieval: Improving Selection Accuracy through Category Routing and Description Disambiguation** (Xie Jingjing; Agent / tool routing; PDF page 8).

**Goal:** Given a natural-language query and a set of tools that may be semantically similar, return the correct tool ID, or `NONE` when no tool can perform the requested action. Evaluate retrieval errors separately from the final LLM selection errors.

**Proposed title:** CARE-Route: Confidence-Aware and Reliable Tool Routing for LLM Agents.

**Research questions:**
- **RQ1:** Can confidence-aware category routing + fallback improve reliable tool retrieval over global BM25/dense retrieval and fixed category routing?
- **RQ2:** Can applicability and inapplicability notes improve tool selection and out-of-scope rejection?
- **RQ3:** What trade-offs arise among accuracy, candidate-tool tokens, model-call counts, and (optionally) latency?

**Non-goals:** train/fine-tune an LLM; run real shopping/financial tools; multi-step planning; asynchronous agent workflows; broad multi-agent orchestration; claims of production-grade generalization from 40 tools.

## B. Professor's original mandatory scope

| ID | Requirement |
|---|---|
| R1 | B0: all 40 tools supplied to the LLM. |
| R2 | B1: BM25 top-k retrieval, followed by LLM selection. |
| R3 | B2: embedding top-k retrieval, followed by LLM selection. |
| R4 | Select at least one prescribed improvement: **category routing with fallback when uncertain**, or short disambiguating applicability/difference descriptions. This project uses category routing as the main improvement. |
| R5 | 40 tools, including **six groups of easily confused tools**. |
| R6 | 40 dev queries and 120 test queries, of which **20 test queries have no applicable tool**. |
| R7 | Run top-k at k=3 and k=5. |
| R8 | Report Recall@k, final selection accuracy, precision/recall on no-tool detection, candidate tokens, number of calls. |

Do not claim the professor required implementation of full external service APIs or model fine-tuning.

## C. Methods and contributions

| Code | Method | Required status |
|---|---|---|
| B0 | All-tool LLM selection (no retrieval) | Mandatory baseline |
| B1 | BM25 top-k then same LLM selector | Mandatory baseline |
| B2 | Dense embedding top-k then same LLM selector | Mandatory baseline |
| M1 | Fixed category route, then dense top-k | Proposed diagnostic ablation |
| M2 | Category similarity margin; fallback to global search if uncertain; dense top-k | **Primary proposed extension** |
| M3 | M2 + structured applicability constraints for candidate selection/`NONE` | **Secondary extension**, only after M2 and baselines pass |

M1/M2 use category embeddings or simple category descriptions; **no supervised category classifier is required**. Let `s1` and `s2` be the two highest category similarities and `margin=s1-s2`. Route to the highest-scoring category when `margin >= tau`; otherwise search the full repository. This margin is an **uncalibrated heuristic**, not a probabilistic confidence estimate. Choose `tau` only from dev data, report fallback frequency, and log any high-margin incorrect routes. If a category has fewer than `k` eligible tools, use a documented global fill/fallback policy consistently across M1/M2.

M3 stores applicability conditions as **research metadata**, not new real-world tool permissions. Use an explicit `NONE` label. Report extra token cost and include a fair control (e.g., B2 with enriched descriptions) if resources permit so gains are not automatically attributed to routing logic.

## D. Tool catalog and labeling

Use a single coherent synthetic environment (recommended: simulated e-commerce customer support) to keep gold labels auditable. Six confusing groups can include: order status vs package tracking; request refund vs refund status; account address vs existing-order shipping address; product availability vs inventory reservation; payment method vs payment transaction status; change order vs cancel order.

**Tool schema (`data/tools.json`, list):**

```json
{
  "id": "track_shipping",
  "name": "Track Shipping",
  "category": "logistics",
  "description": "Check current shipping progress of an existing package.",
  "parameters": {"order_id": {"type": "string", "required": true}},
  "applicable_when": ["User asks where a shipped package is"],
  "not_applicable_when": ["User wants to cancel an order"]
}
```

**Query schema (`data/dev_queries.json`, `data/test_queries.json`, list):**

```json
{
  "id": "test_0001",
  "query": "Where is my package right now?",
  "gold_tool_id": "track_shipping",
  "is_supported": true,
  "difficulty": "confusable",
  "gold_category": "logistics"
}
```

Unsupported queries have `"gold_tool_id": null`, `"is_supported": false`, and `"gold_category": null`.

- One uniquely correct tool per supported query. Exclude/rewrite genuinely multi-intent queries or adopt a documented separate metric for them; **do not mix** with the mandatory single-label test.
- Tool IDs unique and immutable, category nonempty, description actionable. Parameter schema may be kept minimal because **execution is out of scope**.
- Exactly 40 tools, exactly 40 dev and 120 test. Exactly 20 **unsupported test** examples, i.e. 100 positive test examples.
- Include at least a few unsupported dev examples so no-tool logic can be tuned without consulting the test set.
- Record the six confusing groups in `data/tool_groups.json` and validate each group includes at least two IDs. Human-check gold answers and potential overlaps.
- If query text is LLM-generated, treat it as **draft until reviewed**; include provenance notes and check for near-duplicates or paraphrase-template leakage across dev/test.

## E. Preferred repository structure

```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── configs/experiment.yaml
├── data/
│   ├── tools.json
│   ├── tool_groups.json
│   ├── dev_queries.json
│   └── test_queries.json
├── docs/
│   ├── PROJECT_SPEC.md
│   └── EVALUATION_PROTOCOL.md
├── src/care_route/
│   ├── cli.py
│   ├── schemas.py
│   ├── data_validation.py
│   ├── retrieval/bm25.py
│   ├── retrieval/dense.py
│   ├── routing/category.py
│   ├── selection/base.py
│   ├── selection/mock.py
│   ├── selection/llm.py
│   ├── pipeline.py
│   ├── evaluation/metrics.py
│   └── evaluation/runner.py
├── tests/
├── results/                # gitignored except README / templates
└── reports/
```

This is a suggested structure, not a requirement from the professor. Prefer clean interfaces over a large dependency stack. Use a JSON catalog and in-memory cosine similarity for only 40 tools; Milvus, FAISS server, databases, LangChain and LangGraph are **not required**.

## F. Completion criteria

1. Deterministic schema/data validation with evidence of catalog and split counts.
2. B0/B1/B2 plus fixed category routing M1 and confidence-aware M2 implemented and smoke-tested; M3 if schedule permits.
3. 40/120 query partitions accepted and reviewed (100 supported / 20 unsupported in test).
4. Real-model results (not mock) for B0/B1/B2/M1/M2 at k=3/5 where applicable; identical selector protocol and model settings.
5. Tables, metrics, sample failure cases, ablation on category routing and fallback, and honest limitations.
6. README with installation, reproducibility commands, exact models/config/seeds, and results provenance.
