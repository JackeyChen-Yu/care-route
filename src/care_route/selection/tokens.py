"""Count serialized candidate JSON with the pinned selector tokenizer."""

from collections.abc import Callable
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

TOKENIZER_REPOSITORY = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TOKENIZER_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def load_candidate_counter(path: Path, expected_hash: str) -> Callable[[str], int]:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_hash:
        raise ValueError("DeepSeek candidate tokenizer does not match the configured SHA-256")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise ValueError("Exact candidate counting requires the tokenizers package") from None

    tokenizer = Tokenizer.from_str(data.decode("utf-8"))

    @lru_cache(maxsize=4096)
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count
