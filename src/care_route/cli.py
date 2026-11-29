"""Dataset validation and development retrieval and routing runs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from care_route.data_validation import DATA_FILE, ValidationReport, read_bundle, validate_bundle
from care_route.evaluation.plots import render_figures
from care_route.evaluation.runner import evaluate
from care_route.pipeline import THRESHOLD_METHODS, run_dev
from care_route.retrieval.dense import MODEL_DIR
from care_route.routing.tuning import tune
from care_route.selection.deepseek import DeepSeek


@contextmanager
def atomic_output(path: Path):
    if path.exists():
        raise ValueError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            yield file
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.split != "dev":
        parser.error("Only development runs are available. The held-out split is reserved for evaluation.")
    if (args.method == "b0") != (args.k is None):
        parser.error("Omit --k for b0. Use --k 3 or --k 5 for other methods.")
    if (args.method in THRESHOLD_METHODS) != (args.tau is not None):
        parser.error("Pass --tau for m2 and m3 only. Use tune-routing to select a development threshold.")
    if args.tau is not None and not 0 <= args.tau <= 2:
        parser.error("--tau must be finite and between 0 and 2")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    path = args.output
    try:
        rows_written = calls = errors = 0
        with atomic_output(path) as file:
            selector = DeepSeek() if args.llm_backend == "deepseek" else None
            rows = run_dev(args.data, args.model_dir, args.method, args.k, selector, args.limit,
                           threshold=args.tau, query_ids=tuple(args.query_id or ()))
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows_written += 1
                if selector is not None:
                    calls += row["result"]["llm_calls"]
                    errors += row["result"]["error_type"] is not None
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {rows_written} development records to {path} ({calls} API calls, {errors} invalid outputs)")
    return 0


def tune_command(args: argparse.Namespace) -> int:
    try:
        with atomic_output(args.output) as file:
            report = tune(args.data, args.model_dir)
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Selected dev tau={report['selected_tau']:.2f}; wrote {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CARE-Route dataset validation and development experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-data", help="Validate the combined dataset")
    validate.add_argument("--data", type=Path, default=DATA_FILE)
    validate.add_argument("--fixture-mode", action="store_true", help="Small synthetic tests only; relax official scale checks")
    validate.add_argument("--format", choices=("text", "json"), default="text", help="Machine-readable JSON or readable diagnostics")
    run = commands.add_parser("run", help="Run a development baseline or routing method")
    run.add_argument("--method", choices=("b0", "b1", "b2", "b2-enriched", "m1", "m2", "m3"), required=True)
    run.add_argument("--split", choices=("dev", "test"), required=True)
    run.add_argument("--k", type=int, choices=(3, 5))
    run.add_argument("--tau", type=float, help="M2/M3 confidence margin threshold")
    run.add_argument("--llm-backend", choices=("deepseek", "retrieval-only"), required=True)
    run.add_argument("--output", type=Path, required=True)
    subset = run.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Process only the first N development queries")
    subset.add_argument("--query-id", action="append", help="Process this development query ID; repeat for more")
    tuning = commands.add_parser("tune-routing", help="Tune M2 on dev retrieval only")
    tuning.add_argument("--output", type=Path, required=True)
    for command in (run, tuning):
        command.add_argument("--data", type=Path, default=DATA_FILE)
        command.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    evaluation = commands.add_parser("evaluate", help="Run or reproduce the pinned combined evaluation")
    evaluation.add_argument("--config", type=Path, required=True)
    evaluation.add_argument("--split", choices=("test",), required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--plan", action="store_true", help="Verify and persist the plan without sending requests")
    plot = commands.add_parser("plot-results", help="Render charts from an existing metrics.csv")
    plot.add_argument("--results-dir", type=Path, default=Path("results/evaluation_v1"))
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_command(args, parser)
    if args.command == "tune-routing":
        return tune_command(args)
    if args.command == "plot-results":
        try:
            figures = render_figures(args.results_dir)
        except (ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        for figure in figures:
            print(figure)
        return 0
    if args.command == "evaluate":
        try:
            evaluate(args.config, args.output_dir, plan_only=args.plan)
        except (ValueError, OSError, sqlite3.Error) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0
    try:
        bundle, _ = read_bundle(args.data)
        report = validate_bundle(bundle, fixture_mode=args.fixture_mode)
    except (OSError, ValueError) as exc:
        report = ValidationReport("combined", errors=[f"Cannot read {args.data}: {exc}"])
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"{'PASS' if report.valid else 'FAIL'} [{report.mode}] — {report.review_status}")
        print("Counts: " + ", ".join(f"{key}={value}" for key, value in report.counts.items()))
        print("Official evaluation ready: false")
        for error in report.errors:
            print(f"ERROR: {error}", file=sys.stderr)
        for warning in report.warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
