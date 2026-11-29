"""DeepSeek chat selector and a local cache of sanitized responses."""

from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
import sqlite3

from care_route.selection import APPLICABILITY_SYSTEM_PROMPT, SYSTEM_PROMPT, Reply, prompt_version

HOST = "api.deepseek.com"
ENDPOINT = "/chat/completions"
MODEL = "deepseek-flash"
MODEL_VERSION = "DeepSeek-V4.1-Flash-1017"
CACHE_PATH = Path(".cache/deepseek.sqlite3")
SETTINGS = {
    "model": MODEL,
    "thinking": {"type": "disabled"},
    "temperature": 0,
    "max_tokens": 64,
    "response_format": {"type": "json_object"},
}


def cache_context(enriched: bool = False) -> dict:
    return {"endpoint": f"https://{HOST}{ENDPOINT}", "model_version": MODEL_VERSION,
            "prompt_version": prompt_version(enriched), "settings": SETTINGS}


def _count(usage: dict, field: str) -> int | None:
    value = usage.get(field)
    return value if type(value) is int and value >= 0 else None


class RequestError(ValueError):
    def __init__(self, message: str, *, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


def request_for(user_message: str, *, enriched: bool = False) -> tuple[str, bytes]:
    body = json.dumps({**SETTINGS, "messages": [
        {"role": "system", "content": APPLICABILITY_SYSTEM_PROMPT if enriched else SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    context = json.dumps(cache_context(enriched), sort_keys=True).encode("utf-8")
    return sha256(context + b"\0" + body).hexdigest(), body


class DeepSeek:
    def __init__(self, cache_path: Path = CACHE_PATH):
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("Set DEEPSEEK_API_KEY in the environment for DeepSeek selection")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path = cache_path

    def request_new(self, body: bytes) -> Reply:
        connection = HTTPSConnection(HOST, timeout=45)
        try:
            connection.request("POST", ENDPOINT, body, {
                "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            })
            response = connection.getresponse()
            if response.status != 200:
                raise RequestError(f"DeepSeek API returned HTTP {response.status}",
                                   retryable=response.status in {408, 429} or response.status >= 500)
            try:
                data = json.loads(response.read())
                choice = data["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice["finish_reason"]
                served_model = data["model"]
                usage = data.get("usage") or {}
                if (content is not None and not isinstance(content, str)
                        or not isinstance(finish_reason, str) or not isinstance(served_model, str)
                        or not isinstance(usage, dict)):
                    raise TypeError
            except (KeyError, ValueError, IndexError, TypeError):
                raise RequestError("DeepSeek returned a malformed API response", retryable=False) from None
        except (OSError, HTTPException):
            raise RequestError("Could not reach the DeepSeek API", retryable=True) from None
        finally:
            connection.close()

        request_id = data.get("id")
        return Reply(content.replace(self.api_key, "[REDACTED]") if content else None,
                     finish_reason.replace(self.api_key, "[REDACTED]"),
                     served_model.replace(self.api_key, "[REDACTED]"),
                     _count(usage, "prompt_tokens"), _count(usage, "completion_tokens"),
                     request_id=request_id.replace(self.api_key, "[REDACTED]") if isinstance(request_id, str) else None,
                     provider_prompt_cache_hit_tokens=_count(usage, "prompt_cache_hit_tokens"))

    def complete(self, user_message: str, *, enriched: bool = False) -> Reply:
        key, body = request_for(user_message, enriched=enriched)
        connection = sqlite3.connect(self.cache_path, timeout=50)
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL)")
                cached = connection.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
                if cached:
                    return Reply(**{**json.loads(cached[0]), "cache_hit": True})
                reply = self.request_new(body)
                connection.execute("INSERT INTO replies VALUES (?, ?)", (key, json.dumps(asdict(reply))))
                return reply
        finally:
            connection.close()
