"""Development-only runner for baselines and category routing."""

from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import sys
from time import monotonic
from typing import Protocol

from care_route.data_validation import read_bundle, validate_bundle
from care_route.retrieval import rank
from care_route.retrieval.bm25 import BM25, VERSION as BM25_VERSION
from care_route.retrieval.dense import Dense, ENCODER_VERSION, MODEL as EMBEDDING_MODEL, MiniLM, REVISION
from care_route.routing.category import CategoryRouter, VERSION as ROUTING_VERSION
from care_route.schemas import Candidate, Query, RunRecord, SelectionResult, Tool
from care_route.selection import Reply, Selector, make_prompt, parse_prediction, prompt_version
from care_route.selection.deepseek import MODEL, MODEL_VERSION, cache_context

SEED = 5701
THRESHOLD_METHODS = frozenset({"m2", "m3"})
ENRICHED_METHODS = frozenset({"m3", "b2-enriched"})


class Retriever(Protocol):
    def search(self, text: str, k: int) -> tuple[Candidate, ...]: ...


def digest(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def source_fingerprint() -> str:
    package_dir = Path(__file__).parent
    return digest({
        str(path.relative_to(package_dir)): sha256(path.read_bytes()).hexdigest()
        for path in package_dir.rglob("*.py")
    })


def load_dev(path: Path) -> tuple[list[Tool], list[Query], str, str]:
    data, _ = read_bundle(path)
    report = validate_bundle(data, dev_only=True)
    if not report.valid:
        raise ValueError("Invalid development data:\n" + "\n".join(report.errors))
    return (
        [Tool.from_dict(row) for row in data["tools"]],
        [Query.from_dict(row) for row in data["dev"]],
        digest({key: data[key] for key in ("dev", "tools", "groups")}),
        digest(data["tools"]),
    )


def build_retriever(method: str, tools: list[Tool], model_dir: Path) -> tuple[Retriever | CategoryRouter | None, str]:
    if method == "b0":
        return None, "all-tools-ascending-id-v1"
    if method == "b1":
        return BM25(tools), BM25_VERSION
    encoder = MiniLM(model_dir)
    with encoder.model_path.open("rb") as model, encoder.tokenizer_path.open("rb") as tokenizer:
        version = ":".join((EMBEDDING_MODEL, REVISION, ENCODER_VERSION, encoder.session.get_providers()[0],
                            file_digest(model, "sha256").hexdigest(),
                            file_digest(tokenizer, "sha256").hexdigest()))
    index = Dense(tools, encoder)
    if method == "m1" or method in THRESHOLD_METHODS:
        return CategoryRouter(tools, index), f"{version}:{ROUTING_VERSION}"
    return index, version


def run_dev(
    data_path: Path, model_dir: Path, method: str, k: int | None,
    selector: Selector | None, limit: int | None, *, threshold: float | None = None,
    query_ids: tuple[str, ...] = (),
) -> Iterator[dict]:
    if (method in THRESHOLD_METHODS) != (threshold is not None):
        raise ValueError("A threshold is required for M2 and M3 only")
    if (method == "b0") != (k is None) or (k is not None and k not in {3, 5}):
        raise ValueError("B0 takes no k; other methods require k=3 or k=5")
    tools, queries, data_hash, tools_hash = load_dev(data_path)
    if query_ids:
        requested = set(query_ids)
        missing = requested - {query.id for query in queries}
        if missing:
            raise ValueError("Unknown development query IDs: " + ", ".join(sorted(missing)))
        if len(requested) != len(query_ids) or limit is not None:
            raise ValueError("Pass unique query IDs without a limit")
        queries = [query for query in queries if query.id in requested]
    for row, prompt in prepare_run(
        tools, queries[:limit], data_hash, tools_hash, model_dir, method, k,
        split="dev", threshold=threshold, use_selector=selector is not None,
    ):
        if selector is None:
            yield row
        else:
            started = monotonic()
            reply = selector.complete(prompt, enriched=method in ENRICHED_METHODS)
            yield selected_record(row, reply, (monotonic() - started) * 1000)


def prepare_run(
    tools: list[Tool], queries: list[Query], data_hash: str, tools_hash: str,
    model_dir: Path, method: str, k: int | None, *, split: str, threshold: float | None,
    use_selector: bool, token_counter: Callable[[str], int] | None = None, tokenizer_id: str = "unmeasured",
) -> Iterator[tuple[dict, str]]:
    enriched = method in ENRICHED_METHODS
    by_id = {tool.id: tool for tool in tools}
    retriever, retrieval_version = build_retriever(method, tools, model_dir)
    source_revision = source_fingerprint()
    runtime = f"Python {platform.python_version()} on {sys.platform}/{platform.machine()}"
    config_hash = digest({"selector": cache_context(enriched) if use_selector else None, "method": method, "k": k,
                          "retrieval": retrieval_version, "threshold": threshold, "seed": SEED,
                          "source": source_revision, "query_ids": [query.id for query in queries]})
    all_tools = rank(((tool.id, 0.0) for tool in tools), len(tools)) if retriever is None else ()
    for query in queries:
        gold_category = by_id[query.gold_tool_id].category if query.gold_tool_id is not None else None
        diagnostics = {}
        if retriever is None:
            candidates = all_tools
        elif isinstance(retriever, CategoryRouter):
            assert k is not None
            candidates, route = retriever.retrieve(retriever.score(query.query), k, threshold)
            diagnostics = route.diagnostics(gold_category)
        else:
            assert k is not None
            candidates = retriever.search(query.query, k)
        candidate_tools = [by_id[row.tool_id] for row in candidates]
        prompt, serialized = make_prompt(query.query, candidate_tools, enriched=enriched)
        candidate_tokens = extra_tokens = None
        if token_counter is not None:
            candidate_tokens = token_counter(serialized)
            extra_tokens = 0
            if enriched:
                _, baseline = make_prompt(query.query, candidate_tools)
                extra_tokens = candidate_tokens - token_counter(baseline)
        yield {
            "query_id": query.id, "gold_tool_id": query.gold_tool_id, "gold_category": gold_category,
            "difficulty": query.difficulty, "method": method, "split": split,
            "k": k, "candidates": [candidate.to_dict() for candidate in candidates],
            "llm_calls": 0, "provenance": "retrieval_only", "retrieval_version": retrieval_version,
            "runtime": runtime, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "dataset_hash": data_hash,
            "tool_description_hash": tools_hash, "config_hash": config_hash,
            "source_revision": source_revision, "seed": SEED,
            "prompt_version": prompt_version(enriched), "tokenizer": tokenizer_id,
            "candidate_tokens": candidate_tokens, "additional_candidate_tokens": extra_tokens,
            **diagnostics,
        }, prompt


def selected_record(
    row: dict, reply: Reply, latency_ms: float | None, *, api_attempts: int | None = None,
    request_hash: str | None = None,
) -> dict:
    row = dict(row)
    candidates = tuple(Candidate.from_dict(item) for item in row.pop("candidates"))
    prediction, error = parse_prediction(reply, {candidate.tool_id for candidate in candidates})
    result = SelectionResult(
        query_id=row.pop("query_id"), predicted_tool_id=prediction, candidates=candidates,
        candidate_tokens=row.pop("candidate_tokens"), total_prompt_tokens=reply.prompt_tokens,
        total_completion_tokens=reply.completion_tokens,
        llm_calls=int(not reply.cache_hit) if api_attempts is None else api_attempts,
        latency_ms=latency_ms, raw_response=reply.content if reply.content and reply.content.strip() else None,
        error_type=error,
    )
    row["model_config_hash"] = row.pop("config_hash")
    row.pop("llm_calls")
    row.update(result=result, backend="deepseek", model_name=MODEL, model_version=MODEL_VERSION,
               provenance="real_model", cache_hit=reply.cache_hit, served_model=reply.served_model,
               logical_llm_calls=1, provider_request_id=reply.request_id, request_hash=request_hash,
               provider_prompt_cache_hit_tokens=reply.provider_prompt_cache_hit_tokens)
    return RunRecord(**row).to_dict()
