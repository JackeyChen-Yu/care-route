import json

import pytest

from care_route.cli import main
from care_route.retrieval import tool_text
from care_route.retrieval.dense import Dense
from care_route.routing.category import CategoryRouter
from care_route.routing.tuning import THRESHOLDS, tune
from care_route.schemas import Query, Tool


class FixtureEncoder:
    """Small hand-assigned vectors for testing routing decisions."""

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts):
        return [self.vectors[text] for text in texts]


@pytest.fixture
def catalog():
    tools = [
        Tool(f"{category}{index}", category, category, "Fixture")
        for category in ("alpha", "beta") for index in reversed(range(5))
    ]
    encoder = FixtureEncoder({
        tool_text(tools[0]): (1, 0), tool_text(tools[-1]): (0, 1),
        "tie": (1, 1), "mostly alpha": (3, 1), "mostly beta": (1, 3),
    })
    return tools, encoder


def test_tie_and_low_margin_global_fallback(catalog):
    tools, encoder = catalog
    index = Dense(tools, encoder)
    router = CategoryRouter(tools, index)
    scores = router.score("tie")
    fixed, fixed_route = router.retrieve(scores, 3)
    at_threshold, at_route = router.retrieve(scores, 3, 0.0)
    global_candidates, fallback = router.retrieve(scores, 3, 0.03)
    assert [candidate.tool_id for candidate in fixed] == ["alpha0", "alpha1", "alpha2"]
    assert fixed == at_threshold and at_route.route_reason == "margin_at_least_tau"
    assert fixed_route.predicted_category == "alpha" and fixed_route.s1 == fixed_route.s2
    assert fixed_route.margin == 0.0 and fixed_route.diagnostics("beta")["wrong_high_margin_route"] is None
    assert global_candidates == index.search("tie", 3)
    assert fallback.diagnostics("beta")["fallback_reason"] == "low_margin"


def test_wrong_high_margin_route_excludes_gold(catalog):
    tools, encoder = catalog
    router = CategoryRouter(tools, Dense(tools, encoder))
    candidates, route = router.retrieve(router.score("mostly alpha"), 3, 0.10)
    assert not route.fallback and route.margin > 0.10
    assert "beta0" not in [candidate.tool_id for candidate in candidates]
    assert route.diagnostics("beta")["wrong_high_margin_route"] is True
    assert route.diagnostics(None)["wrong_high_margin_route"] is None


@pytest.mark.parametrize("tau", [None, 0.10])
def test_insufficient_category_falls_back_to_full_ranking(catalog, tau):
    tools, encoder = catalog
    tools = tools[3:]
    index = Dense(tools, encoder)
    router = CategoryRouter(tools, index)
    candidates, route = router.retrieve(router.score("mostly alpha"), 3, tau)
    assert candidates == index.search("mostly alpha", 3)
    assert route.fallback and route.route_reason == "insufficient_category_tools"


def test_single_category_and_unassigned_catalog(catalog):
    tools, encoder = catalog
    index = Dense(tools[:5], encoder)
    router = CategoryRouter(tools[:5], index)
    candidates, route = router.retrieve(router.score("tie"), 3, 0.15)
    assert route.s2 is None and route.margin is None
    assert route.route_reason == "single_category" and not route.fallback and len(candidates) == 3
    unassigned = CategoryRouter([], index)
    candidates, route = unassigned.retrieve(unassigned.score("tie"), 3, 0.15)
    assert candidates == index.search("tie", 3)
    assert route.fallback and route.route_reason == "no_categories" and route.category_scores == {}


def test_empty_catalog_never_encodes_the_query():
    router = CategoryRouter([], Dense([], FixtureEncoder({})))
    candidates, route = router.retrieve(router.score("unseen text"), 3, 0.10)
    assert not candidates and route.predicted_category is None
    assert route.route_reason == "empty_catalog" and route.fallback


@pytest.mark.parametrize("method,args", [
    ("m2", []), ("m2", ["--tau", "nan"]), ("m2", ["--tau", "-0.01"]), ("m1", ["--tau", "0.10"]),
])
def test_invalid_taus_fail_before_retrieval(tmp_path, method, args):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--split", "dev", "--method", method, "--k", "3", *args,
              "--llm-backend", "retrieval-only", "--output", str(tmp_path / "out.jsonl")])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_tuning_selection_and_saved_cli_result(monkeypatch, tmp_path, catalog):
    tools, encoder = catalog
    override = {"alpha0": (1, 1), "beta0": (1, 1)}
    tools = [
        Tool(tool.id, tool.id, tool.category, tool.description)
        for tool in tools
    ]
    encoder.vectors.update({tool_text(tool): override.get(tool.id, (1, 0) if tool.category == "alpha" else (0, 1))
                            for tool in tools})
    router = CategoryRouter(tools, Dense(tools, encoder))
    queries = [Query("q", "tie", "beta0", True, "confusable"), Query("r", "mostly beta", None, False, "unsupported")]
    monkeypatch.setattr("care_route.routing.tuning.load_dev", lambda _: (tools, queries, "data-digest", "tool-digest"))
    monkeypatch.setattr("care_route.routing.tuning.build_retriever", lambda *args: (router, "fixture"))
    report = tune(tmp_path, tmp_path)
    assert report["selected_tau"] == 0.03
    assert report["threshold_grid"] == THRESHOLDS and report["split"] == "dev"
    rows = {item["threshold"]: item["by_k"]["3"] for item in report["summary"] if item["method"] == "m2"}
    assert rows[0.00]["recall_at_k"] == 0
    assert rows[0.03]["recall_at_k"] == 1 and rows[0.03]["fallback_rate"] == 0.5
    output = tmp_path / "sensitivity.json"
    assert main(["tune-routing", "--output", str(output)]) == 0
    stored = json.loads(output.read_text())
    assert stored["config_hash"] == report["config_hash"]
    assert stored["selected_tau"] == report["selected_tau"]
