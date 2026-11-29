import json
from pathlib import Path

import pytest

from care_route.cli import main
from care_route.retrieval.bm25 import BM25
from care_route.retrieval.dense import Dense
from care_route.schemas import Tool

DATA = Path(__file__).parents[1] / "data"


def test_bm25_retrieves_fixture_gold_and_breaks_ties_by_id(dataset):
    tools = [Tool.from_dict(row) for row in dataset["tools"]]
    index = BM25(tools)
    assert index.search("carrier latest progress location", 3)[0].tool_id == "track_shipping"
    assert [row.tool_id for row in index.search("zzznomatch", 5)] == sorted(tool.id for tool in tools)
    assert index.search("carrier progress", 3) == BM25(list(reversed(tools))).search("carrier progress", 3)


def test_dense_uses_cosine_and_breaks_ties_by_id(dataset):
    class FixtureEncoder:
        def encode(self, texts):
            return [[0, 2] if "carrier" in text else [10, 0] for text in texts]

    tools = [Tool.from_dict(row) for row in reversed(dataset["tools"])]
    candidates = Dense(tools, FixtureEncoder()).search("where is my carrier parcel?", 3)
    assert [row.tool_id for row in candidates] == ["track_shipping", "order_status", "refund_status"]
    assert [row.score for row in candidates] == [1, 0, 0]


@pytest.mark.parametrize("method,k,expected", [("b0", [], 40), ("b1", ["--k", "3"], 3)])
def test_dev_cli_reads_only_dev_and_never_overwrites_output(tmp_path, method, k, expected):
    bundle = json.loads((DATA / "benchmark_v1.json").read_text())
    bundle["queries"] = None
    path = tmp_path / "data.json"
    path.write_text(json.dumps(bundle))
    output = tmp_path / "out.jsonl"
    args = ["run", "--method", method, *k, "--split", "dev", "--llm-backend", "retrieval-only",
            "--output", str(output), "--data", str(path), "--limit", "2"]
    assert main(args) == 0
    original = output.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert len(rows) == 2
    assert all(len(row["candidates"]) == expected for row in rows)
    assert all(row["llm_calls"] == 0 and row["provenance"] == "retrieval_only" for row in rows)
    assert all("predicted_tool_id" not in row for row in rows)
    assert main(args) == 1
    assert output.read_bytes() == original
