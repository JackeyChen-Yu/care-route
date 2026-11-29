"""In-memory Okapi BM25 with fixed parameters and lexical tie breaking."""

from collections import Counter
from math import fsum, log1p
import re

from care_route.retrieval import rank, tool_text
from care_route.schemas import Candidate, Tool

K1 = 1.2
B = 0.75
VERSION = "okapi-k1-1.2-b-0.75-word-v1"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    def __init__(self, tools: list[Tool]):
        self.documents = {tool.id: Counter(tokenize(tool_text(tool))) for tool in tools}
        frequencies = Counter(term for doc in self.documents.values() for term in doc)
        self.idf = {
            term: log1p((len(self.documents) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }
        lengths = {tool_id: sum(doc.values()) for tool_id, doc in self.documents.items()}
        mean = sum(lengths.values()) / max(len(lengths), 1) or 1.0
        self.normalizers = {
            tool_id: K1 * (1 - B + B * length / mean) for tool_id, length in lengths.items()
        }

    def search(self, text: str, k: int) -> tuple[Candidate, ...]:
        terms = sorted(set(tokenize(text)) & self.idf.keys())
        scores = (
            (tool_id, fsum(self.idf[term] * doc[term] * (K1 + 1)
                           / (doc[term] + self.normalizers[tool_id]) for term in terms))
            for tool_id, doc in self.documents.items()
        )
        return rank(scores, k)
