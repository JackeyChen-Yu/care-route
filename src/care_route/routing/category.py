"""Route by cosine similarity to category centroids, with optional fallback."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import fsum
from typing import Any

from care_route.retrieval.dense import Dense, cosine_unit, normalize
from care_route.schemas import Candidate, Tool

VERSION = "unit-tool-centroid-global-when-small-v1"


@dataclass(frozen=True)
class ScoredQuery:
    vector: tuple[float, ...]
    categories: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Route:
    predicted_category: str | None
    category_scores: dict[str, float]
    s1: float | None
    s2: float | None
    margin: float | None
    threshold: float | None
    fallback: bool
    route_reason: str

    def diagnostics(self, gold_category: str | None) -> dict[str, Any]:
        wrong = (self.predicted_category != gold_category
                 if gold_category is not None and self.predicted_category is not None else None)
        return {
            **asdict(self),
            "fallback_reason": self.route_reason if self.fallback else None,
            "gold_category": gold_category,
            "wrong_high_margin_route": (
                wrong and not self.fallback and self.margin >= self.threshold
                if wrong is not None and self.margin is not None and self.threshold is not None else None
            ),
        }


class CategoryRouter:
    def __init__(self, tools: list[Tool], index: Dense):
        self.index = index
        categories = {tool.id: tool.category for tool in tools}
        self.members: dict[str, set[str]] = defaultdict(set)
        vectors = defaultdict(list)
        for tool_id, vector in index.vectors:
            category = categories.get(tool_id)
            if category:
                self.members[category].add(tool_id)
                vectors[category].append(vector)
        self.prototypes = {
            category: normalize([fsum(component) / len(group) for component in zip(*group, strict=True)])
            for category, group in vectors.items()
        }

    def score(self, text: str) -> ScoredQuery:
        if not self.index.vectors:
            return ScoredQuery((), ())
        vector = self.index.embed_query(text)
        categories = ((category, cosine_unit(vector, prototype))
                      for category, prototype in self.prototypes.items())
        return ScoredQuery(vector, tuple(sorted(categories, key=lambda pair: (-pair[1], pair[0]))))

    def retrieve(
        self, query: ScoredQuery, k: int, threshold: float | None = None,
    ) -> tuple[tuple[Candidate, ...], Route]:
        if threshold is not None and not 0 <= threshold <= 2:
            raise ValueError("Tau must be finite and between 0 and 2")
        category, s1 = query.categories[0] if query.categories else (None, None)
        s2 = query.categories[1][1] if len(query.categories) > 1 else None
        margin = s1 - s2 if s1 is not None and s2 is not None else None
        if not self.index.vectors:
            reason = "empty_catalog"
        elif category is None:
            reason = "no_categories"
        elif len(self.members[category]) < k:
            reason = "insufficient_category_tools"
        elif threshold is None:
            reason = "fixed_category"
        elif margin is None:
            reason = "single_category"
        elif margin < threshold:
            reason = "low_margin"
        else:
            reason = "margin_at_least_tau"
        fallback = reason in {"empty_catalog", "no_categories", "insufficient_category_tools", "low_margin"}
        eligible = None if fallback else self.members[category]
        candidates = self.index.rank_vector(query.vector, k, eligible)
        route = Route(category, dict(query.categories), s1, s2, margin, threshold, fallback, reason)
        return candidates, route
