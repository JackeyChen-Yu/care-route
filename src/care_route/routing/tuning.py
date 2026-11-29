"""Compare routing candidates and select one shared threshold using dev only."""

from datetime import datetime, timezone
from pathlib import Path

from care_route.pipeline import SEED, build_retriever, digest, load_dev, source_fingerprint
from care_route.routing.category import CategoryRouter
from care_route.schemas import Query

THRESHOLDS = (0.00, 0.03, 0.06, 0.10, 0.15)
K_VALUES = (3, 5)
OBJECTIVE = "Maximize total supported hits across k=3 and k=5; ties favor fewer fallbacks, then smaller tau."


def _compare(router: CategoryRouter, queries: list[Query], categories: dict[str, str]) -> list[dict]:
    scored = [(query, router.score(query.query)) for query in queries]
    supported = sum(query.is_supported for query in queries)
    if not supported:
        raise ValueError("Threshold tuning requires at least one supported development query")
    summary = []
    for method, threshold in [("b2", None), ("m1", None), *(("m2", tau) for tau in THRESHOLDS)]:
        metrics = {}
        for k in K_VALUES:
            hits = fallbacks = 0
            wrong_high_margin = []
            for query, scores in scored:
                if method == "b2":
                    candidates = router.index.rank_vector(scores.vector, k)
                else:
                    candidates, route = router.retrieve(scores, k, threshold)
                    fallbacks += route.fallback
                    gold_category = categories.get(query.gold_tool_id) if query.gold_tool_id is not None else None
                    if route.diagnostics(gold_category)["wrong_high_margin_route"]:
                        wrong_high_margin.append(query.id)
                hits += any(candidate.tool_id == query.gold_tool_id for candidate in candidates)
            metrics[str(k)] = {
                "supported_hits": hits, "supported_queries": supported, "recall_at_k": hits / supported,
                "fallbacks": fallbacks, "queries": len(queries), "fallback_rate": fallbacks / len(queries),
                "wrong_high_margin_query_ids": wrong_high_margin,
            }
        summary.append({"method": method, "threshold": threshold, "by_k": metrics})
    return summary


def _tuning_key(row: dict) -> tuple[int, int, float]:
    metrics = row["by_k"].values()
    return (-sum(item["supported_hits"] for item in metrics),
            sum(item["fallbacks"] for item in metrics), row["threshold"])


def tune(data_path: Path, model_dir: Path) -> dict:
    tools, queries, data_hash, tools_hash = load_dev(data_path)
    router, retrieval_version = build_retriever("m2", tools, model_dir)
    assert isinstance(router, CategoryRouter)
    summary = _compare(router, queries, {tool.id: tool.category for tool in tools})
    selected = min((row for row in summary if row["method"] == "m2"), key=_tuning_key)
    config = {
        "split": "dev", "threshold_grid": THRESHOLDS, "k_values": K_VALUES,
        "objective": OBJECTIVE, "retrieval_version": retrieval_version,
        "source_revision": source_fingerprint(), "seed": SEED,
    }
    return {
        **config, "provenance": "dev_retrieval_tuning", "selected_tau": selected["threshold"],
        "config_hash": digest(config), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_hash": data_hash, "tool_description_hash": tools_hash, "summary": summary,
    }
