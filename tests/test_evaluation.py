import json
from hashlib import sha256
from pathlib import Path

import pytest

from care_route.evaluation.config import load_evaluation_data
from care_route.evaluation.metrics import write_token_usage
from care_route.selection.tokens import load_candidate_counter


DATA = Path(__file__).parents[1] / "data" / "benchmark_v1.json"


def config_for(path):
    return {"data": {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}}


def test_combined_data_has_the_full_catalog_and_expected_counts():
    tools, queries, data, annotations = load_evaluation_data(config_for(DATA), DATA.parent)
    assert len(tools) == 40 and len(queries) == len(annotations) == 168
    assert sum(not query.is_supported for query in queries) == 44
    assert data["suite"] == "care-route-xj09-combined-v1"


def test_evaluation_rejects_structurally_valid_changes(tmp_path):
    path = tmp_path / DATA.name
    path.write_bytes(DATA.read_bytes())
    config = config_for(path)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match the pinned configuration"):
        load_evaluation_data(config, tmp_path)


def test_evaluation_requires_approval_provenance(tmp_path):
    path = tmp_path / DATA.name
    bundle = json.loads(DATA.read_bytes())
    bundle["provenance"]["original_benchmark_approval"]["role"] = "unknown"
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="Missing original benchmark approval provenance"):
        load_evaluation_data(config_for(path), tmp_path)


def test_token_counting_rejects_a_different_tokenizer(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="does not match the configured SHA-256"):
        load_candidate_counter(path, "0" * 64)


def test_token_usage_report_requires_provider_counts(tmp_path):
    path = tmp_path / "token_usage.csv"
    prediction = {
        "method": "b2",
        "result": {
            "query_id": "fixture",
            "candidate_tokens": 15,
            "total_prompt_tokens": None,
            "total_completion_tokens": 5,
        },
    }
    with pytest.raises(ValueError, match="Incomplete token measurement"):
        write_token_usage(path, [prediction])
    assert not path.exists()
