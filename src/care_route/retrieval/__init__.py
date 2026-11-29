"""Shared inputs and deterministic ranking for the retrieval baselines."""

from collections.abc import Iterable

from care_route.schemas import Candidate, Tool


def tool_text(tool: Tool) -> str:
    return f"{tool.name}. {tool.description}"


def rank(scores: Iterable[tuple[str, float]], k: int) -> tuple[Candidate, ...]:
    if k < 1:
        raise ValueError("k must be positive")
    ordered = sorted(scores, key=lambda pair: (-pair[1], pair[0]))
    return tuple(Candidate(tool_id, score, position)
                 for position, (tool_id, score) in enumerate(ordered[:k], 1))
