from pathlib import Path

import pytest

from care_route.cli import main
from care_route.pipeline import run_dev
from care_route.retrieval.dense import Dense
from care_route.routing.category import CategoryRouter
from care_route.schemas import Query, Tool
from care_route.selection import Reply, parse_prediction

DATA = Path(__file__).parents[1] / "data"


def test_m3_and_dense_control_preserve_candidates_without_guessing_tokens(monkeypatch, tmp_path):
    tools = [
        Tool(tool_id, tool_id, "payments", f"Description for {tool_id}",
             applicable_when=("Read available credit",), not_applicable_when=("Cash out balance",))
        for tool_id in ("gift_card_balance", "payment_status", "retry_payment")
    ]
    queries = [Query("diag", "Cash out my gift card balance", None, False, "unsupported")]

    class FixtureEncoder:
        def encode(self, texts):
            return [(1, 0)] * len(texts)

    index = Dense(tools, FixtureEncoder())
    router = CategoryRouter(tools, index)
    monkeypatch.setattr("care_route.pipeline.load_dev", lambda _: (tools, queries, "data", "catalog"))
    monkeypatch.setattr("care_route.pipeline.build_retriever", lambda method, *_: (
        router if method in {"m2", "m3"} else index, "fixture",
    ))
    dense, = run_dev(tmp_path, tmp_path, "b2", 3, None, None)
    control, = run_dev(tmp_path, tmp_path, "b2-enriched", 3, None, None)
    routed, = run_dev(tmp_path, tmp_path, "m2", 3, None, None, threshold=0.10)
    enriched, = run_dev(tmp_path, tmp_path, "m3", 3, None, None, threshold=0.10)
    assert dense["candidates"] == control["candidates"] == routed["candidates"] == enriched["candidates"]
    assert routed["route_reason"] == enriched["route_reason"] == "single_category"
    assert all(row["candidate_tokens"] is None and row["additional_candidate_tokens"] is None
               for row in (dense, control, routed, enriched))
    # Mock response tests the documented abstention contract, not model behavior.
    response = Reply('{"tool_id":"NONE"}', "stop", "mock-unit-test", None, None)
    assert parse_prediction(response, {candidate["tool_id"] for candidate in enriched["candidates"]}) == ("NONE", None)


def test_held_out_id_cannot_be_used_as_development_diagnostic(tmp_path, capsys):
    output = tmp_path / "out.jsonl"
    status = main(["run", "--method", "m3", "--split", "dev", "--k", "3", "--tau", "0.10",
                   "--llm-backend", "retrieval-only", "--data", str(DATA / "benchmark_v1.json"),
                   "--query-id", "test_0001", "--output", str(output)])
    assert status == 1 and "Unknown development query IDs" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("args", [["--query-id", "dev_0001", "--limit", "1"], []])
def test_m3_requires_tau_and_exclusive_diagnostic_arguments(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--method", "m3", "--split", "dev", "--k", "3",
              "--llm-backend", "retrieval-only", "--output", str(tmp_path / "out.jsonl"), *args])
    assert exc.value.code == 2
