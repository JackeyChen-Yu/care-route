"""Unified selection, retrieval and abstention metrics."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

FIELDS = {
    "routing_excluded_gold": "Wrong category excluded gold",
    "retrieval_omitted_gold": "Retriever omitted gold",
    "selector_wrong_tool": "Selector chose another candidate",
    "false_none": "Selector abstained with gold present",
    "unsupported_assigned_tool": "Selector assigned a tool to an unsupported request",
    "invalid_output": "Invalid selector output",
}


def write_csv(path: Path, rows: list[dict], keys: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, keys or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostic(record: dict, query: dict) -> dict:
    result = record["result"]
    ids = [row["tool_id"] for row in result["candidates"]]
    gold = record["gold_tool_id"]
    prediction = result["predicted_tool_id"]
    gold_present = gold is not None and gold in ids
    abstained = result["error_type"] is None and prediction == "NONE"
    correct = result["error_type"] is None and prediction == (gold or "NONE")
    error = None
    if not correct:
        if result["error_type"] is not None:
            error = "invalid_output"
        elif gold is None:
            error = "unsupported_assigned_tool"
        elif not gold_present:
            routed_wrong = (
                record.get("fallback") is False
                and record.get("predicted_category") not in {None, record["gold_category"]}
            )
            error = "routing_excluded_gold" if routed_wrong else "retrieval_omitted_gold"
        elif abstained:
            error = "false_none"
        else:
            error = "selector_wrong_tool"
    return {
        "method": record["method"], "k": record["k"], "query_id": query["id"], "query": query["query"],
        "difficulty": query["difficulty"], "gold_tool_id": gold, "predicted_tool_id": prediction,
        "correct": correct, "gold_present": gold_present, "abstained": abstained,
        "false_abstention": gold is not None and abstained, "error_category": error,
        "selector_error_type": result["error_type"], "candidate_ids": ids, "gold_category": record["gold_category"],
        "predicted_category": record["predicted_category"], "margin": record["margin"],
        "fallback": record["fallback"], "fallback_reason": record["fallback_reason"],
        "wrong_high_margin_route": record["wrong_high_margin_route"],
        "candidate_tokens": result["candidate_tokens"], "prompt_tokens": result["total_prompt_tokens"],
        "completion_tokens": result["total_completion_tokens"], "logical_llm_calls": record["logical_llm_calls"],
        "new_api_attempts": result["llm_calls"], "request_hash": record["request_hash"],
        "provider_prompt_cache_hit_tokens": record["provider_prompt_cache_hit_tokens"],
    }


def average(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return mean(values) if values else None


def aggregate(rows: list[dict], method: str, k: int | None) -> dict:
    n = len(rows)
    supported = sum(row["gold_tool_id"] is not None for row in rows)
    correct = sum(row["correct"] for row in rows)
    hits = sum(row["gold_present"] for row in rows)
    tp_none = sum(row["abstained"] and row["gold_tool_id"] is None for row in rows)
    fp_none = sum(row["false_abstention"] for row in rows)
    routed = [row for row in rows if row["fallback"] is not None]
    fallbacks = sum(row["fallback"] for row in routed)
    counts = Counter(row["error_category"] for row in rows)
    return {
        "method": method, "k": k, "queries": n, "supported": supported, "unsupported": n - supported,
        "correct": correct, "accuracy": correct / n,
        "supported_accuracy": sum(row["correct"] and row["gold_tool_id"] is not None for row in rows) / supported if supported else None,
        "recall_hits": hits if k is not None else None,
        "recall_at_k": hits / supported if supported and k is not None else None,
        "no_tool_tp": tp_none, "no_tool_fp": fp_none, "no_tool_fn": n - supported - tp_none,
        "no_tool_precision": tp_none / (tp_none + fp_none) if tp_none + fp_none else 0.0,
        "no_tool_recall": tp_none / (n - supported) if n > supported else None,
        "mean_candidate_tokens": average(rows, "candidate_tokens"),
        "mean_prompt_tokens": average(rows, "prompt_tokens"),
        "mean_completion_tokens": average(rows, "completion_tokens"),
        "logical_llm_calls": sum(row["logical_llm_calls"] for row in rows),
        "new_api_attempts": sum(row["new_api_attempts"] for row in rows),
        "fallbacks": fallbacks if routed else None,
        "fallback_rate": fallbacks / n if routed else None,
        "wrong_high_margin_routes": sum(row["wrong_high_margin_route"] is True for row in rows) if method in {"m2","m3"} else None,
        **{error: counts[error] for error in FIELDS},
    }


def summarize(records: list[dict], queries: dict) -> tuple[list[dict], list[dict], list[str]]:
    groups = defaultdict(list)
    for record in records:
        query = queries[record["result"]["query_id"]]
        row = diagnostic(record, query)
        row.update(cohort=query.get("cohort"), pair_id=query.get("pair_id"))
        groups[record["method"], record["k"]].append(row)
    metrics = [aggregate(rows, method, k) for (method, k), rows in groups.items()]
    errors = [row for rows in groups.values() for row in rows if row["error_category"]]
    columns = list(next(iter(groups.values()))[0])
    return metrics, errors, columns


def write_errors(path: Path, errors: list[dict], columns: list[str]) -> None:
    write_csv(path, [row | {"candidate_ids": json.dumps(row["candidate_ids"])} for row in errors], columns)


def write_token_usage(path: Path, records: list[dict]) -> None:
    rows = []
    for record in records:
        result = record["result"]
        candidates, prompt, completion = (
            result[field] for field in ("candidate_tokens", "total_prompt_tokens", "total_completion_tokens")
        )
        if any(type(value) is not int or value < 0 for value in (candidates, prompt, completion)):
            raise ValueError(f"Incomplete token measurement for {record['method']} / {result['query_id']}")
        rows.append({
            "method": record["method"], "k": record["k"], "query_id": result["query_id"],
            "candidate_tokens": candidates, "prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion, "provider_request_id": record["provider_request_id"],
            "cache_hit": record["cache_hit"], "new_api_attempts": result["llm_calls"],
            "candidate_tokenizer": record["tokenizer"],
        })
    write_csv(path, rows)
