"""Cosine retrieval with a local, pinned MiniLM sentence encoder."""

from collections.abc import Sequence
from math import fsum, hypot, isfinite
from pathlib import Path
from platform import machine
from typing import Protocol

from care_route.retrieval import rank, tool_text
from care_route.schemas import Candidate, Tool

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIR = Path(".cache/minilm-1110a24")
ENCODER_VERSION = "masked-mean-max256-v1"


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def normalize(vector: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in vector)
    norm = hypot(*values)
    if not values or not isfinite(norm) or not all(map(isfinite, values)):
        raise ValueError("Encoder produced an empty or non-finite vector")
    return tuple(value / norm for value in values) if norm else values


def cosine_unit(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, fsum(a * b for a, b in zip(left, right, strict=True))))


class Dense:
    def __init__(self, tools: list[Tool], encoder: Encoder):
        self.encoder = encoder
        ordered = sorted(tools, key=lambda tool: tool.id)
        vectors = encoder.encode([tool_text(tool) for tool in ordered]) if ordered else []
        self.vectors = [(tool.id, normalize(vector)) for tool, vector in zip(ordered, vectors, strict=True)]
        dimensions = {len(vector) for _, vector in self.vectors}
        if len(dimensions) > 1:
            raise ValueError("Encoder produced inconsistent catalog vector dimensions")
        self.dimension = next(iter(dimensions), 0)

    def embed_query(self, text: str) -> tuple[float, ...]:
        raw_vector, = self.encoder.encode([text])
        vector = normalize(raw_vector)
        if len(vector) != self.dimension:
            raise ValueError("Query vector dimension does not match catalog vector dimension")
        return vector

    def rank_vector(
        self, vector: tuple[float, ...], k: int, eligible: set[str] | None = None,
    ) -> tuple[Candidate, ...]:
        return rank(((tool_id, cosine_unit(vector, candidate)) for tool_id, candidate in self.vectors
                     if eligible is None or tool_id in eligible), k)

    def search(self, text: str, k: int) -> tuple[Candidate, ...]:
        return self.rank_vector(self.embed_query(text), k) if self.vectors else rank((), k)


class MiniLM:
    """Encode on CPU using the local ONNX and tokenizer files. No downloads."""

    def __init__(self, directory: Path = MODEL_DIR):
        filename = "model_qint8_arm64.onnx" if machine() in ("arm64", "aarch64") else "model.onnx"
        self.model_path = directory / filename
        self.tokenizer_path = directory / "tokenizer.json"
        if not self.model_path.is_file() or not self.tokenizer_path.is_file():
            raise ValueError(f"B2 requires {self.model_path} and {self.tokenizer_path}. See README.md.")
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError("B2 requires the optional dense dependencies. See README.md.") from exc

        self.np = np
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        encodings = self.tokenizer.encode_batch(list(texts))
        feeds = {
            name: self.np.asarray([getattr(row, field) for row in encodings], dtype=self.np.int64)
            for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                ("token_type_ids", "type_ids"))
        }
        hidden, = self.session.run(["last_hidden_state"], {
            item.name: feeds[item.name] for item in self.session.get_inputs()
        })
        mask = feeds["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return pooled.tolist()
