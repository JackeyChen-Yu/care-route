# CARE-Route

**Confidence-aware tool retrieval for LLM agents**

Given an e-commerce request and a catalog of 40 tools, CARE-Route selects a single tool ID or returns `NONE` when no tool applies. The XJ09 experiment tests whether category routing, global fallback, and explicit applicability notes improve that decision.

[Benchmark](data/benchmark_v1.json) · [Evaluation report](reports/PHASE5_REPORT.md) · [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) · [Project specification](docs/PROJECT_SPEC.md)

## Results at a glance

**Global dense retrieval (B2) reached 97.62% accuracy with 79.2% fewer API input tokens than the all-tools baseline.** Adding applicability notes produced the highest observed accuracy, correcting one additional request out of 168 while increasing mean API input from 264.6 to 518.9 tokens.

![Selection accuracy versus DeepSeek-reported input tokens](reports/artifacts/figures/accuracy_vs_input_tokens.png)

| Method | Accuracy | Recall@5 | Correct refusals | Mean API input tokens |
|---|---:|---:|---:|---:|
| B0 · All 40 tools | 96.43% | — | 39/44 | 1,274.0 |
| B1 · BM25 | 89.88% | 87.10% | 43/44 | 268.3 |
| B2 · Global dense retrieval | 97.62% | 98.39% | 42/44 | 264.6 |
| M1 · Category routing | 88.69% | 85.48% | 43/44 | 266.6 |
| M2 · Category routing + fallback | 97.02% | 97.58% | 42/44 | 265.7 |
| M3 · M2 + applicability notes | 97.62% | 97.58% | 43/44 | 520.4 |
| B2 + applicability notes | **98.21%** | 98.39% | 43/44 | 518.9 |

The table shows the all-tools baseline and the six configurations at `k=5`. Accuracy covers all 168 evaluation queries. Recall@5 covers the 124 queries with an applicable tool. Input counts come from DeepSeek's recorded API usage and include the full selector prompt.

[Accuracy and retrieval recall](reports/artifacts/figures/accuracy_and_recall.png) · [False assignments and false abstentions](reports/artifacts/figures/abstention_errors.png) · [Full metrics CSV](reports/artifacts/metrics.csv)

## How the experiment works

Each method assembles candidates from the same catalog. A shared DeepSeek Flash selector reads the request and candidates, then returns a tool ID or `NONE`.

| Configuration | What it tests |
|---|---|
| **B0** | How the selector performs with the entire catalog. |
| **B1** | Whether BM25 lexical matching can retrieve the right tool in a short list. |
| **B2** | Whether global MiniLM embedding similarity retrieves the right tool when wording differs. |
| **M1** | Whether restricting retrieval to the highest-scoring category improves selection. This is the course project's prescribed improvement. |
| **M2** | Whether a global fallback recovers missed tools when the two leading category scores are close. The development-selected margin threshold is `0.10`. |
| **M3** | Whether adding applicability notes to M2's candidates helps the selector recognize requests outside their scope. |
| **B2 + notes** | Whether the same notes help with global dense retrieval. |

The frozen benchmark contains **40 tools** across **11 groups of easily confused tools**. The **40 development queries** are used for tuning. The merged evaluation includes the original **120 held-out queries** and **24 pairs** that change one applicability condition at a time. Across the **168 evaluation queries**, 124 have an applicable tool and 44 expect `NONE`.

The saved evaluation contains **2,184 predictions** across 13 configurations at `k=3` and `k=5`, including 317 new DeepSeek requests and 1,867 predictions that reused an existing response.

## Quick start

From the project root, create the Python 3.11 environment and run a local BM25 retrieval check.

```bash
conda env create -f environment.yml
conda activate 5701
python -m pip install -e '.[dev,dense,evaluation,plots]'
python -m care_route.cli validate-data
python -m pytest -q -p no:cacheprovider
python -m care_route.cli run --method b1 --split dev --k 3 \
  --llm-backend retrieval-only --output /tmp/care-route-dev.jsonl
```

## Reproduce the evaluation

The [experiment configuration](configs/experiment.yaml) pins the dataset, MiniLM revision, tokenizer, prompts, selector settings, and routing threshold. Run the plan to validate the inputs before evaluating.

<details>
<summary>Install the pinned model files</summary>

On Apple Silicon, download the following artifacts. For another architecture, use compatible MiniLM ONNX weights from the same revision and record their SHA-256 in the configuration for a separate run.

```bash
mkdir -p .cache/minilm-1110a24 .cache/deepseek-tokenizer
model_url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$model_url/tokenizer.json" -o .cache/minilm-1110a24/tokenizer.json
curl -fL "$model_url/onnx/model_qint8_arm64.onnx" -o .cache/minilm-1110a24/model_qint8_arm64.onnx

tokenizer_url=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json
curl -fL "$tokenizer_url" -o .cache/deepseek-tokenizer/tokenizer.json
```

The evaluator verifies the pinned file hashes. It uses the DeepSeek tokenizer to count the candidate JSON separately from the API usage for the full request.

</details>

The figures and metrics in this repository come from the original completed run. The released dataset replaces sample contact and address details while preserving the labels. The commands below validate the released inputs and regenerate the published charts from the archived CSV without API calls.

```bash
python -m care_route.cli tune-routing --output /tmp/care-route-tuning.json
python -m care_route.cli evaluate --config configs/experiment.yaml \
  --split test --output-dir results/evaluation_release --plan
python -m care_route.cli plot-results --results-dir reports/artifacts
```

To run a new evaluation on the released dataset, set `DEEPSEEK_API_KEY` in your shell and repeat the `evaluate` command with `--plan` removed. The runner checkpoints responses and writes predictions and metrics to the chosen output directory.
