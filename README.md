# CARE-Route / XJ09

CARE-Route selects one e-commerce tool or returns `NONE`. The project keeps
one [dataset](data/benchmark_v1.json) containing 40 tools, 11 confusion
groups, 40 development queries and 168 evaluation queries. The development
queries are used for tuning. The evaluation has 124 supported and 44 unsupported
queries. [Report](reports/PHASE5_REPORT.md)

The repository includes archived aggregate metrics and figures from the original
completed evaluation across 13 configurations. The release normalizes sample
contact details while preserving the benchmark labels, so a fresh evaluation
uses the sanitized dataset. The repository includes the code, tests and aggregate
artifacts. API credentials and individual provider responses stay with the local
experiment. [Project specification](docs/PROJECT_SPEC.md) · [Evaluation protocol](docs/EVALUATION_PROTOCOL.md)

## Setup

Use Python 3.11 from the `5701` Conda environment. For a new installation,
create it with `conda env create -f environment.yml` and install this package
with `python -m pip install -e '.[dev,dense,evaluation,plots]'`.

The configuration pins the MiniLM model and the tokenizer by SHA-256.
For an Apple Silicon installation, download the two pinned model artifacts.

```bash
mkdir -p .cache/minilm-1110a24
model_url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$model_url/tokenizer.json" -o .cache/minilm-1110a24/tokenizer.json
curl -fL "$model_url/onnx/model_qint8_arm64.onnx" -o .cache/minilm-1110a24/model_qint8_arm64.onnx
```

For a different architecture, use the compatible MiniLM ONNX file from the
same revision and record its hash in the configuration for a separate run.

The evaluation also uses the published DeepSeek-V4.1-Flash-1017 tokenizer
to count candidate JSON. Download the pinned tokenizer before evaluating.

```bash
mkdir -p .cache/deepseek-tokenizer
tokenizer_url=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json
curl -fL "$tokenizer_url" -o .cache/deepseek-tokenizer/tokenizer.json
```

The evaluator verifies the tokenizer's SHA-256 before counting.

## Run

Run from the project root.

```bash
python -m care_route.cli validate-data
python -m care_route.cli run --method m3 --split dev --k 5 --tau 0.10 \
  --llm-backend retrieval-only --output /tmp/care-route-dev.jsonl
python -m care_route.cli tune-routing --output /tmp/care-route-tuning.json
python -m care_route.cli evaluate --config configs/experiment.yaml \
  --split test --output-dir results/evaluation_v1 --plan
python -m care_route.cli plot-results --results-dir reports/artifacts
pytest -q -p no:cacheprovider
```

The plan command verifies the model files and sanitized benchmark without API
calls. To evaluate the sanitized dataset, set `DEEPSEEK_API_KEY` in your shell
and repeat the evaluation command without `--plan`. The runner stores a
checkpoint and writes predictions and metrics in the chosen results directory.

All 13 evaluation configurations and both prompt variants are pinned in
`configs/experiment.yaml`. The combined data file also records the original
benchmark provenance.

`plot-results` needs Matplotlib, available through the `plots` extra. It reads
the completed `metrics.csv` and writes three PNGs in the results directory's
`figures/` folder without making model requests. The cost chart uses DeepSeek's
reported input tokens.
