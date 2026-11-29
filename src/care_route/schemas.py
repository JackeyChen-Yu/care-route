"""Strict, dependency-free typed contracts; input strings are always data.

JSON arrays decode into tuples. No coercion, executable templates, tool execution,
or interpretation of descriptions as instructions takes place here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime
import math
import re
from types import UnionType
from typing import Any, Literal, Self, Union, get_args, get_origin, get_type_hints


class SchemaError(ValueError):
    """Input does not satisfy a typed record contract."""


def _decode(value: Any, annotation: Any, path: str) -> Any:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, UnionType):
        for choice in args:
            try:
                return _decode(value, choice, path)
            except SchemaError:
                pass
        raise SchemaError(f"{path}: value does not match {annotation}")
    if origin is Literal:
        if not any(type(value) is type(item) and value == item for item in args):
            raise SchemaError(f"{path}: expected one of {args}")
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise SchemaError(f"{path}: expected an array")
        return tuple(_decode(item, args[0], f"{path}[{i}]") for i, item in enumerate(value))
    if origin is dict:
        if not isinstance(value, dict):
            raise SchemaError(f"{path}: expected an object")
        return {
            _decode(key, args[0], f"{path}.key"): _decode(item, args[1], f"{path}.{key}")
            for key, item in value.items()
        }
    if is_dataclass(annotation):
        if isinstance(value, annotation):
            return value
        return annotation.from_dict(value, path=path)
    if annotation is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise SchemaError(f"{path}: expected a finite number")
        return float(value)
    if annotation is type(None):
        if value is not None:
            raise SchemaError(f"{path}: expected null")
        return None
    if type(value) is not annotation:
        raise SchemaError(f"{path}: expected {annotation.__name__}")
    if annotation is str and not value.strip():
        raise SchemaError(f"{path}: string must be nonempty")
    return value


class Record:
    """Dataclass mixin with strict construction and JSON-compatible serialization."""

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for item in fields(self):
            object.__setattr__(self, item.name, _decode(
                getattr(self, item.name), hints[item.name], f"{type(self).__name__}.{item.name}"
            ))

    @classmethod
    def from_dict(cls, data: Any, *, path: str | None = None) -> Self:
        path = path or cls.__name__
        if not isinstance(data, dict):
            raise SchemaError(f"{path}: expected an object")
        names = {item.name for item in fields(cls)}
        extra = set(data) - names
        if extra:
            raise SchemaError(f"{path}: unknown fields: {', '.join(sorted(extra))}")
        try:
            return cls(**data)
        except (TypeError, SchemaError) as exc:
            raise SchemaError(f"{path}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _identifier(value: str, path: str) -> None:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value) or value == "NONE":
        raise SchemaError(f"{path}: expected an identifier starting with a letter; NONE is reserved")


@dataclass(frozen=True)
class Parameter(Record):
    type: Literal["string", "integer", "number", "boolean", "object", "array"]
    required: bool = False
    description: str | None = None


@dataclass(frozen=True)
class Tool(Record):
    id: str
    name: str
    category: str
    description: str
    parameters: dict[str, Parameter] = field(default_factory=dict)
    applicable_when: tuple[str, ...] = ()
    not_applicable_when: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.id, "Tool.id")
        if self.category != self.category.strip():
            raise SchemaError("Tool.category: surrounding whitespace is not allowed")


@dataclass(frozen=True)
class Query(Record):
    id: str
    query: str
    gold_tool_id: str | None
    is_supported: bool
    difficulty: str
    gold_category: str | None = None
    single_intent: bool | None = None
    ambiguity_note: str | None = None
    provenance: str | None = None
    human_reviewed: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.id, "Query.id")
        if self.is_supported:
            if self.gold_tool_id is None:
                raise SchemaError("Query.gold_tool_id: supported query requires one tool ID")
            _identifier(self.gold_tool_id, "Query.gold_tool_id")
        elif self.gold_tool_id is not None or self.gold_category is not None:
            raise SchemaError("Query: unsupported query requires null gold_tool_id and gold_category")
        if self.single_intent is False:
            raise SchemaError("Query.single_intent: multi-intent queries must be rewritten or excluded")


@dataclass(frozen=True)
class ToolGroup(Record):
    id: str
    tool_ids: tuple[str, ...]
    overlap_notes: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.id, "ToolGroup.id")
        if len(self.tool_ids) < 2 or len(set(self.tool_ids)) != len(self.tool_ids):
            raise SchemaError("ToolGroup.tool_ids: requires at least two distinct IDs")
        for tool_id in self.tool_ids:
            _identifier(tool_id, "ToolGroup.tool_ids")


@dataclass(frozen=True)
class Candidate(Record):
    tool_id: str
    score: float
    rank: int

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.tool_id, "Candidate.tool_id")
        if self.rank < 1:
            raise SchemaError("Candidate.rank: must be positive")


@dataclass(frozen=True)
class SelectionResult(Record):
    """Output contract only; invalid model output must retain an explicit error."""

    query_id: str
    predicted_tool_id: str | None  # null when an invalid output has no parseable tool ID
    candidates: tuple[Candidate, ...]
    candidate_tokens: int | None = None
    total_prompt_tokens: int | None = None
    total_completion_tokens: int | None = None
    llm_calls: int | None = None
    latency_ms: float | None = None
    raw_response: str | None = None
    error_type: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.query_id, "SelectionResult.query_id")
        ids = [candidate.tool_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise SchemaError("SelectionResult.candidates: duplicate tool IDs")
        if [candidate.rank for candidate in self.candidates] != list(range(1, len(ids) + 1)):
            raise SchemaError("SelectionResult.candidates: ranks must be contiguous and ordered from 1")
        if self.predicted_tool_id not in (*ids, "NONE") and self.error_type is None:
            raise SchemaError("SelectionResult: prediction outside candidates requires error_type")
        for name in ("candidate_tokens", "total_prompt_tokens", "total_completion_tokens", "llm_calls", "latency_ms"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise SchemaError(f"SelectionResult.{name}: must be nonnegative")


@dataclass(frozen=True)
class RunRecord(Record):
    """Per-query record for selector output and experiment provenance."""

    result: SelectionResult
    method: Literal["b0", "b1", "b2", "b2-enriched", "m1", "m2", "m3"]
    split: Literal["dev", "test"]
    k: Literal[3, 5] | None
    gold_tool_id: str | None
    backend: str
    model_name: str
    model_version: str
    prompt_version: str
    model_config_hash: str
    tool_description_hash: str
    dataset_hash: str
    timestamp_utc: str
    seed: int
    source_revision: str
    tokenizer: str
    predicted_category: str | None = None
    margin: float | None = None
    threshold: float | None = None
    fallback: bool | None = None
    fallback_reason: str | None = None
    provenance: Literal["unit_test_mock", "real_model"] = "unit_test_mock"
    cache_hit: bool | None = None
    served_model: str | None = None
    retrieval_version: str | None = None
    runtime: str | None = None
    gold_category: str | None = None
    category_scores: dict[str, float] | None = None
    s1: float | None = None
    s2: float | None = None
    route_reason: str | None = None
    wrong_high_margin_route: bool | None = None
    additional_candidate_tokens: int | None = None
    difficulty: str | None = None
    logical_llm_calls: int | None = None
    provider_request_id: str | None = None
    provider_prompt_cache_hit_tokens: int | None = None
    request_hash: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.method == "b0") != (self.k is None):
            raise SchemaError("RunRecord.k: B0 requires null; other methods require 3 or 5")
        if self.backend == "mock" and self.provenance != "unit_test_mock":
            raise SchemaError("RunRecord.provenance: mock cannot be a real-model record")
        try:
            timestamp = datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SchemaError("RunRecord.timestamp_utc: invalid ISO timestamp") from exc
        if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
            raise SchemaError("RunRecord.timestamp_utc: must include UTC timezone")
