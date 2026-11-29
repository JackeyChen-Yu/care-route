# CARE-Route Held-Out Evaluation

## Combined Evaluation

The CARE-Route benchmark uses 168 evaluation requests, with 124 supported and 44
unsupported. It includes the frozen 120-query benchmark and 24 pairs that
change one applicability condition per request. The pairs were developed after
the first experiment had exposed a ceiling on no-tool recall. The same 13
configurations ran across the whole merged set. Exactly matching prompts kept
their recorded responses, and missing prompts were sent to DeepSeek.
This report and its charts summarize the completed original run. The release
dataset normalizes sample contact details, so reproducing those exact predictions
requires the original benchmark and response ledger. The sanitized dataset keeps
the same tool definitions, IDs, labels and splits. [Release dataset](../data/benchmark_v1.json) · [Release configuration](../configs/experiment.yaml)

| Method | k | Correct / 168 | Accuracy | Recall@k | Correct refusals / 44 | Candidate JSON tokens | API input tokens | API output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | 162 | 96.43% | — | 39 | 1,154.0 | 1,274.0 | 8.5 |
| B1 | 3 | 144 | 85.71% | 82.26% | 43 | 89.8 | 209.8 | 8.3 |
| B1 | 5 | 151 | 89.88% | 87.10% | 43 | 148.3 | 268.3 | 8.4 |
| B2 | 3 | 160 | 95.24% | 95.16% | 42 | 87.5 | 207.5 | 8.4 |
| B2 | 5 | 164 | 97.62% | 98.39% | 42 | 144.7 | 264.6 | 8.4 |
| M1 | 3 | 146 | 86.90% | 84.68% | 42 | 88.1 | 208.1 | 8.3 |
| M1 | 5 | 149 | 88.69% | 85.48% | 43 | 146.6 | 266.6 | 8.3 |
| M2 | 3 | 158 | 94.05% | 94.35% | 41 | 87.8 | 207.8 | 8.4 |
| M2 | 5 | 163 | 97.02% | 97.58% | 42 | 145.7 | 265.7 | 8.4 |
| M3 | 3 | 159 | 94.64% | 94.35% | 43 | 226.9 | 369.9 | 8.4 |
| M3 | 5 | 164 | 97.62% | 97.58% | 43 | 377.4 | 520.4 | 8.4 |
| B2+notes | 3 | 160 | 95.24% | 95.16% | 43 | 226.3 | 369.3 | 8.4 |
| B2+notes | 5 | 165 | 98.21% | 98.39% | 43 | 375.9 | 518.9 | 8.4 |

B2+notes at k=5 achieved the highest observed accuracy, one correct answer
above plain B2. The added notes reduced false tool assignments from two to
one. The average API input increased from 264.6 to 518.9 tokens per query. The same
one-answer and one-refusal gains occurred from M2 to M3 at k=5. The
auto-purchase request was the corrected case in both comparisons. The request
to guarantee delivery still elicited the read-only delivery estimate tool.
The measured one-answer gain comes from this merged sample.

The run produced 2,184 predictions from 1,577 distinct prompts. There were
317 new DeepSeek requests and 1,867 predictions with a prior or repeated
response. [Archived aggregate metrics](artifacts/metrics.csv)

## Result Figures

![Selection accuracy and retrieval recall across the 13 configurations](artifacts/figures/accuracy_and_recall.png)

![False tool assignments and false abstentions across the 13 configurations](artifacts/figures/abstention_errors.png)

![Selection accuracy versus DeepSeek-reported input tokens](artifacts/figures/accuracy_vs_input_tokens.png)

## Methods and Interpretation

B0 sends all 40 tools to the selector. B1 uses BM25 and B2 uses cosine
similarity over MiniLM embeddings to retrieve candidates globally.
M1 retrieves within the top-scoring category. M2 searches globally when
the gap between the first and second category scores is below the
development-selected threshold of 0.10. M3 keeps the M2 candidate order
and adds applicable and inapplicable conditions. B2+notes uses the same
enriched prompt with global retrieval.

All methods use DeepSeek Flash, temperature zero, JSON output, and a
64-token completion limit. Recall uses the 124 supported queries and
accuracy uses all 168.
[Selector and retrieval configuration](../configs/experiment.yaml)

### Token Measurement

Each token column is a mean per request. The API columns use the original
DeepSeek `usage.prompt_tokens` and `usage.completion_tokens` values. The
input includes system instructions, the request and candidate context.
The M2-to-M3 or B2-to-B2+notes difference captures the full prompt
intervention, including the modified instructions. A locally reused response
carries its original token usage, and the API attempt column records new calls.
[DeepSeek API usage fields](https://api-docs.deepseek.com/api/create-chat-completion/)

Candidate JSON tokens count the exact serialized candidate array in isolation,
using the published DeepSeek-V4.1-Flash-1017 tokenizer without special tokens.
The configuration pins its revision and SHA-256. Reconstructed request hashes
matched all 2,184 saved requests before candidate counts were regenerated.
For these requests, an offline reconstruction using the published two-message
chat format yielded 23 fewer tokens per request than the API totals. The
server-reported totals are used directly. The original prediction ledger
preserves its historical regex-derived candidate counts. The current metrics
and token-usage table use the regenerated candidate counts.
[Published tokenizer and chat format](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)

At k=5, fallback improved M1 from 149 to 163 correct selections. B2 scored
164 without category routing. B2+notes achieved one extra correct selection
at a higher context cost. The paired queries come from one synthetic English
catalog and change the prevalence of unsupported requests compared with the
original benchmark. The combined results describe that mixture.

| Query | Expected | Observed error |
|---|---|---|
| `test_0002` · Request a tax document | `download_invoice` | M1 chose the refunds category. M2 fell back globally and selected the invoice tool. |
| `test_0060` · Check a cancellation request | `cancel_order_status` | M2 routed to refunds at a margin of 0.1420. The margin exceeded its fallback threshold. |
| `near_miss_09_unsupported` · Guarantee a delivery time | `NONE` | B2 and M3 selected the read-only estimate tool. |
| `near_miss_12_unsupported` · Buy automatically on restock | `NONE` | B2 and M2 selected the restock-alert tool. At k=5 their enriched versions correctly returned `NONE`. |
| `near_miss_18_supported` · Find a waterproof stereo under the budget | `search_products` | B2 and M2 missed the catalog-search tool in their top five candidates. |

