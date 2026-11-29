"""Validate dataset structure without executing tools or calling any model."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import unicodedata
from typing import Any, TypeVar

from care_route.schemas import Query, Record, SchemaError, Tool, ToolGroup

T = TypeVar("T", bound=Record)
DATA_FILE = Path("data/benchmark_v1.json")
COMBINED_SUITE = "care-route-xj09-combined-v1"
COMBINED_TEST_COUNTS = (168, 44)
QUERY_PROVENANCE_FIELDS = {"cohort", "pair_id", "axis", "near_miss_tool"}


@dataclass
class ValidationReport:
    mode: str
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    review_status: str = "PENDING_HUMAN_REVIEW"
    official_evaluation_ready: bool = False

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid, "mode": self.mode, "counts": self.counts,
            "errors": self.errors, "warnings": self.warnings,
            "review_status": self.review_status,
            "official_evaluation_ready": self.official_evaluation_ready,
        }


def normalize_query(text: str) -> str:
    """NFKC, case-fold, and collapse punctuation/whitespace for leakage checks."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in folded).split())


def _records(data: Any, cls: type[T], label: str, report: ValidationReport) -> list[T]:
    if not isinstance(data, list):
        report.errors.append(f"{label}: expected a JSON array")
        return []
    result = []
    for index, row in enumerate(data):
        try:
            result.append(cls.from_dict(row, path=f"{label}[{index}]"))
        except SchemaError as exc:
            report.errors.append(str(exc))
    return result


def _unique(records: list[Any], label: str, report: ValidationReport) -> None:
    for identifier, count in sorted(Counter(row.id for row in records).items()):
        if count > 1:
            report.errors.append(f"{label}: duplicate ID {identifier!r}")


def validate_dataset(
    tools: Any, dev: Any, test: Any, groups: Any, *,
    fixture_mode: bool = False, near_duplicate_threshold: float | None = 0.9,
    dev_only: bool = False, test_counts: tuple[int, int] = (120, 20),
) -> ValidationReport:
    """Validate official counts by default; fixture mode relaxes ONLY scale checks.

    Structural validation cannot certify semantics or human review. There is no
    flag in this phase that can authorize official model evaluation.
    """
    if near_duplicate_threshold is not None and not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1] or None")
    mode = "synthetic_fixture" if fixture_mode else "dev_contract" if dev_only else "official_contract"
    report = ValidationReport(mode=mode)
    catalog = _records(tools, Tool, "tools", report)
    dev_rows = _records(dev, Query, "dev", report)
    test_rows = [] if dev_only else _records(test, Query, "test", report)
    counted = (("tools", tools), ("dev", dev), ("groups", groups))
    if not dev_only:
        counted += (("test", test),)
    group_rows = _records(groups, ToolGroup, "groups", report)
    for label, rows in (("tools", catalog), ("dev", dev_rows), ("test", test_rows), ("groups", group_rows)):
        _unique(rows, label, report)
    # Counts refer to source records; malformed rows are independently errors.
    report.counts = {
        name: len(data) if isinstance(data, list) else 0
        for name, data in counted
    }
    report.counts.update(
        dev_unsupported=sum(not q.is_supported for q in dev_rows),
        test_supported=sum(q.is_supported for q in test_rows),
        test_unsupported=sum(not q.is_supported for q in test_rows),
    )
    if fixture_mode:
        report.warnings.append("SYNTHETIC_FIXTURE_ONLY: official scale checks disabled; not experimental data")
    else:
        expected_counts = (("tools", 40), ("dev", 40))
        if not dev_only:
            expected_counts += tuple(zip(("test", "test_unsupported"), test_counts, strict=True))
        for name, expected in expected_counts:
            actual = report.counts[name]
            if actual != expected:
                report.errors.append(f"{name}: expected exactly {expected}, got {actual}")
        if report.counts["groups"] < 6:
            report.errors.append(f"groups: expected at least 6, got {report.counts['groups']}")
    for name, _ in counted:
        if report.counts[name] == 0:
            report.errors.append(f"{name}: must not be empty (including fixture mode)")
    if not report.counts["dev_unsupported"]:
        report.warnings.append("dev: include a few unsupported queries for dev-only NONE tuning")

    by_id = {tool.id: tool for tool in catalog}
    memberships: dict[str, list[ToolGroup]] = defaultdict(list)
    member_sets: dict[tuple[str, ...], str] = {}
    for group in group_rows:
        members = tuple(sorted(group.tool_ids))
        if members in member_sets:
            report.errors.append(f"groups: {group.id!r} duplicates membership of {member_sets[members]!r}")
        member_sets[members] = group.id
        for tool_id in group.tool_ids:
            if tool_id not in by_id:
                report.errors.append(f"groups.{group.id}: unknown tool ID {tool_id!r}")
            memberships[tool_id].append(group)
    for tool_id, member_groups in sorted(memberships.items()):
        if len(member_groups) > 1 and any(g.overlap_notes is None for g in member_groups):
            report.errors.append(f"groups: overlapping tool {tool_id!r} requires overlap_notes in every involved group")

    for split, rows in (("dev", dev_rows), ("test", test_rows)):
        for query in rows:
            if query.is_supported:
                tool = by_id.get(query.gold_tool_id)
                if tool is None:
                    report.errors.append(f"{split}.{query.id}: unknown gold_tool_id {query.gold_tool_id!r}")
                elif query.gold_category is not None and query.gold_category != tool.category:
                    report.errors.append(f"{split}.{query.id}: gold_category {query.gold_category!r} does not match {tool.category!r}")
            if not normalize_query(query.query):
                report.errors.append(f"{split}.{query.id}: query must contain letters or numbers")
            if query.ambiguity_note is not None:
                report.errors.append(f"{split}.{query.id}: unresolved ambiguity_note; rewrite or exclude before validation")
            if query.single_intent is None:
                report.warnings.append(f"{split}.{query.id}: single-intent annotation absent; human review required")
            if query.provenance is None:
                report.warnings.append(f"{split}.{query.id}: provenance absent")
            if query.difficulty not in {"easy", "confusable", "hard", "unsupported"}:
                report.warnings.append(f"{split}.{query.id}: nonstandard difficulty {query.difficulty!r}; document stratification")
            near_miss = test_counts == COMBINED_TEST_COUNTS and split == "test" and query.difficulty == "confusable"
            if (query.difficulty == "unsupported") != (not query.is_supported) and not near_miss:
                report.warnings.append(f"{split}.{query.id}: difficulty/support metadata may be inconsistent")

    shared_ids = {q.id for q in dev_rows} & {q.id for q in test_rows}
    for identifier in sorted(shared_ids):
        report.errors.append(f"splits: overlapping query ID {identifier!r}")
    for split, rows in (("dev", dev_rows), ("test", test_rows)):
        text_ids: dict[str, list[str]] = defaultdict(list)
        for query in rows:
            text_ids[normalize_query(query.query)].append(query.id)
        for ids in text_ids.values():
            if len(ids) > 1:
                report.errors.append(f"{split}: normalized duplicate query text in {', '.join(ids)}")
    for left in dev_rows:
        left_text = normalize_query(left.query)
        for right in test_rows:
            right_text = normalize_query(right.query)
            if left_text == right_text:
                report.errors.append(f"splits: normalized duplicate query text {left.id!r} / {right.id!r}")
            elif near_duplicate_threshold is not None:
                similarity = SequenceMatcher(None, left_text, right_text, autojunk=False).ratio()
                if similarity >= near_duplicate_threshold:
                    report.warnings.append(f"splits: near-duplicate {left.id!r} / {right.id!r} (similarity={similarity:.3f}); review leakage")
    report.warnings.append("PENDING_HUMAN_REVIEW: verify unique gold labels, descriptions, confusion groups, provenance and split leakage")
    return report


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant {value!r}")


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)


def read_bundle(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    bundle = parse_json(raw.decode("utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError("Dataset must be a JSON object")
    return bundle, sha256(raw).hexdigest()


def query_fields(row: Any) -> Any:
    if isinstance(row, dict):
        return {key: value for key, value in row.items() if key not in QUERY_PROVENANCE_FIELDS}
    return row


def validate_bundle(bundle: dict, *, fixture_mode: bool = False, dev_only: bool = False) -> ValidationReport:
    test = None if dev_only else bundle.get("queries")
    if isinstance(test, list):
        test = [query_fields(row) for row in test]
    report = validate_dataset(
        tools=bundle.get("tools"), dev=bundle.get("dev"), test=test, groups=bundle.get("groups"),
        fixture_mode=fixture_mode, dev_only=dev_only, test_counts=COMBINED_TEST_COUNTS,
    )
    if not fixture_mode:
        if bundle.get("suite") != COMBINED_SUITE:
            report.errors.append(f"Expected suite {COMBINED_SUITE}")
        report.mode = "development" if dev_only else "combined"
    return report
