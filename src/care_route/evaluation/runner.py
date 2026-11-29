"""Hash-bound, resumable held-out evaluation with a durable request budget."""

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
from time import monotonic

from care_route.data_validation import COMBINED_SUITE, parse_json
from care_route.evaluation.config import load_config, load_evaluation_data
from care_route.evaluation.metrics import summarize, write_csv, write_errors, write_token_usage
from care_route.pipeline import ENRICHED_METHODS, THRESHOLD_METHODS, digest, prepare_run, selected_record
from care_route.selection import Reply
from care_route.selection.deepseek import DeepSeek, RequestError, request_for
from care_route.selection.tokens import load_candidate_counter


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def persist_plan(path: Path, payload: dict) -> None:
    if path.exists():
        with path.open(encoding="utf-8") as file:
            if json.load(file) != payload:
                raise ValueError(f"Existing {path.name} does not match this evaluation. Use the original configuration and source.")
    else:
        write_json(path, payload)


def prepare(config_path: Path) -> tuple[dict, list[tuple[dict, str]], dict[str, bytes], dict]:
    config, root = load_config(config_path)
    tools, queries, data, annotations = load_evaluation_data(config, root)
    data_hash = data["dataset_sha256"]
    tools_hash = digest([tool.to_dict() for tool in tools])
    model_dir = root / config["embedding"]["directory"]
    embedding_hashes = (config["embedding"]["weights_sha256"], config["embedding"]["tokenizer_sha256"])
    tokenizer = config["candidate_tokenizer"]
    token_counter = load_candidate_counter(root / tokenizer["path"], tokenizer["sha256"])
    tokenizer_id = f"{tokenizer['repository']}:{tokenizer['revision']}:candidate-json"
    rows = []
    requests = {}
    for method in config["evaluation"]["methods"]:
        threshold = config["routing"]["selected_dev_tau"] if method in THRESHOLD_METHODS else None
        for k in ([None] if method == "b0" else config["k_values"]):
            for row, prompt in prepare_run(
                tools, queries, data_hash, tools_hash, model_dir, method, k,
                split="test", threshold=threshold, use_selector=True,
                token_counter=token_counter, tokenizer_id=tokenizer_id,
            ):
                if method not in {"b0", "b1"} and not all(d in row["retrieval_version"] for d in embedding_hashes):
                    raise ValueError("Local MiniLM artifacts do not match the explicitly configured hashes")
                key, request = request_for(prompt, enriched=method in ENRICHED_METHODS)
                requests.setdefault(key, request)
                rows.append((row, key))
    planned = {
        "split": "test", "configuration": config,
        "input_config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "dataset_hash": data_hash, "data": data,
        "source_revision": rows[0][0]["source_revision"], "runtime": rows[0][0]["runtime"],
        "dependency_versions": {name: version(name) for name in ("numpy", "onnxruntime", "tokenizers", "PyYAML")},
        "configuration_hashes": sorted({row["config_hash"] for row, _ in rows}),
        "ordered_request_plan_sha256": digest([key for _, key in rows]),
        "planned_predictions": len(rows), "unique_requests": len(requests),
    }
    return planned, rows, requests, {item["id"]: item for item in annotations}


def _timed_request(selector: DeepSeek, body: bytes) -> tuple[Reply, float, str]:
    start = monotonic()
    reply = selector.request_new(body)
    return reply, (monotonic() - start) * 1000, now()


def _run_requests(
    checkpoint: sqlite3.Connection, requests: dict[str, bytes], selector: DeepSeek,
    *, max_calls: int, workers: int, retry_limit: int,
) -> None:
    completed = {key for key, in checkpoint.execute("SELECT key FROM replies")}
    pending = deque(key for key in requests if key not in completed)
    calls = checkpoint.execute("SELECT count(*) FROM attempts").fetchone()[0]
    if calls + len(pending) > max_calls:
        raise ValueError("The remaining API budget cannot complete this plan")
    if not pending:
        return
    attempts = Counter()
    failure = None
    with ThreadPoolExecutor(max_workers=workers) as executor:
        active = {}
        while pending or active:
            while pending and len(active) < workers and failure is None:
                if calls >= max_calls:
                    failure = "The API attempt budget is exhausted"
                    break
                key = pending.popleft()
                with checkpoint:
                    attempt = checkpoint.execute("INSERT INTO attempts (key, started, status) VALUES (?, ?, 'started')",
                                                 (key, now())).lastrowid
                attempts[key] += 1
                calls += 1
                active[executor.submit(_timed_request, selector, requests[key])] = key, attempt
            if not active:
                break
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in ready:
                key, attempt = active.pop(future)
                try:
                    reply, latency, received = future.result()
                except RequestError as exc:
                    with checkpoint:
                        checkpoint.execute("UPDATE attempts SET status='failed', detail=? WHERE id=?", (str(exc), attempt))
                    if exc.retryable and attempts[key] < retry_limit and calls + len(pending) < max_calls:
                        pending.append(key)
                    else:
                        failure = str(exc)
                    continue
                with checkpoint:
                    checkpoint.execute("INSERT INTO replies VALUES (?, ?, ?, ?)",
                                       (key, json.dumps(asdict(reply), ensure_ascii=False), latency, received))
                    checkpoint.execute("UPDATE attempts SET status='success' WHERE id=?", (attempt,))
                completed.add(key)
                if len(completed) % 50 == 0 or len(completed) == len(requests):
                    print(f"DeepSeek responses checkpointed {len(completed)}/{len(requests)}", flush=True)
    if failure is not None:
        raise ValueError(f"{failure}. Saved responses are retained for resume.")
    if len(completed) != len(requests):
        raise ValueError("Some requests remain incomplete; resume the same evaluation")


def _publish(checkpoint: sqlite3.Connection, rows: list[tuple[dict, str]], directory: Path,
             queries: dict) -> None:
    path = directory / "predictions.jsonl"
    responses = {key: (Reply(**json.loads(payload)), latency, received)
                 for key, payload, latency, received in checkpoint.execute("SELECT * FROM replies")}
    attempts = dict(checkpoint.execute("SELECT key, count(*) FROM attempts GROUP BY key"))
    seen = set()
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row, key in rows:
            reply, latency, received = responses[key]
            reused = key in seen or key not in attempts
            record = selected_record(
                {**row, "timestamp_utc": received}, replace(reply, cache_hit=reused),
                None if reused else latency, api_attempts=0 if reused else attempts[key], request_hash=key,
            )
            annotation = queries[row["query_id"]]
            record.update(cohort=annotation.get("cohort"), response_source="combined_live" if key in attempts else "cached",
                          evaluation_suite=COMBINED_SUITE)
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            seen.add(key)
    temporary.replace(path)
    write_json(directory / "execution.json", {
        "finished_at_utc": now(), "predictions": len(rows), "unique_responses": len(responses),
        "attempts": sum(attempts.values()), "local_reuses": len(rows) - len(responses),
        "first_attempt_utc": checkpoint.execute("SELECT min(started) FROM attempts").fetchone()[0],
        "predictions_sha256": sha256(path.read_bytes()).hexdigest(),
    })


def _read_completed(
    directory: Path, plan: dict, rows: list[tuple[dict, str]], queries: dict,
) -> tuple[dict, list[dict]]:
    execution = parse_json((directory / "execution.json").read_text(encoding="utf-8"))
    saved_plan = parse_json((directory / "config.json").read_text(encoding="utf-8"))
    saved_prompt_order = saved_plan.get("ordered_request_plan_sha256", saved_plan.get("ordered_request_sha256"))
    saved_selector = (saved_plan.get("configuration") or saved_plan)["selector"]
    if (saved_prompt_order != plan["ordered_request_plan_sha256"]
            or saved_selector != plan["configuration"]["selector"]):
        raise ValueError("Completed run does not match the current prompt or selector plan")
    data = (directory / "predictions.jsonl").read_bytes()
    if sha256(data).hexdigest() != execution["predictions_sha256"]:
        raise ValueError("Completed prediction artifact failed its recorded hash check")
    records = [parse_json(line.decode("utf-8")) for line in data.splitlines()]
    if len(records) != len(rows) or execution["predictions"] != len(records):
        raise ValueError("Completed run has the wrong prediction count")
    for record, (row, key) in zip(records, rows, strict=True):
        qid = record["result"]["query_id"]
        if (qid != row["query_id"] or record["request_hash"] != key
                or record["method"] != row["method"] or record["k"] != row["k"]
                or record["gold_tool_id"] != queries[qid]["gold_tool_id"]
                or record["difficulty"] != queries[qid]["difficulty"]
                or record["provenance"] != "real_model"
                or record["served_model"] != saved_selector["model_name"]):
            raise ValueError(f"Completed prediction does not match the current evaluation: {qid}")
        # Preserve the archived response. Replace its historical candidate count only in derived reports.
        record["result"]["candidate_tokens"] = row["candidate_tokens"]
        record["additional_candidate_tokens"] = row["additional_candidate_tokens"]
        record["tokenizer"] = row["tokenizer"]
    return execution, records


def evaluate(config_path: Path, directory: Path, *, plan_only: bool = False) -> None:
    plan, rows, requests, queries = prepare(config_path)
    limits = plan["configuration"]["evaluation"]
    if len(requests) > limits["max_new_api_attempts"]:
        raise ValueError("The unique request count exceeds the configured API attempt budget")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This evaluation directory is already in use") from None
        completed = (directory / "execution.json").exists()
        if not completed:
            persist_plan(directory / "config.json", plan)
        if plan_only:
            if completed:
                _read_completed(directory, plan, rows, queries)
            print(f"Verified {len(queries)} queries, {len(rows)} predictions, "
                  f"{len(requests)} distinct prompts. No requests sent.")
            return
        if not completed:
            checkpoint = sqlite3.connect(directory / "checkpoint.sqlite3")
            try:
                with checkpoint:
                    checkpoint.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL, latency REAL NOT NULL, received TEXT NOT NULL)")
                    checkpoint.execute("CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, key TEXT NOT NULL, started TEXT NOT NULL, status TEXT NOT NULL, detail TEXT)")
                cached = {key for key, in checkpoint.execute("SELECT key FROM replies")}
                if set(requests) - cached:
                    _run_requests(checkpoint, requests, DeepSeek(), max_calls=limits["max_new_api_attempts"],
                                  workers=limits["workers"], retry_limit=limits["max_attempts_per_prompt_per_session"])
                _publish(checkpoint, rows, directory, queries)
            finally:
                checkpoint.close()
        _, records = _read_completed(directory, plan, rows, queries)
        write_token_usage(directory / "token_usage.csv", records)
        metrics, errors, columns = summarize(records, queries)
        write_csv(directory / "metrics.csv", metrics)
        write_errors(directory / "errors.csv", errors, columns)
    action = "Recomputed metrics without new API calls from" if completed else "Completed"
    print(f"{action} {len(records)} predictions in {directory}", flush=True)
