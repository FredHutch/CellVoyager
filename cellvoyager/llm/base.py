"""Provider-neutral client interface and factory."""
from __future__ import annotations

import logging
import os
import re
import threading
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from cellvoyager.llm.errors import LLMConfigError
from cellvoyager.llm.spec import ModelSpec, parse_model_spec
from cellvoyager.llm.structured import complete_via_prompt, parse_into

log = logging.getLogger("cellvoyager.llm")

T = TypeVar("T", bound=BaseModel)

# Neutral message format used by every client:
#   {"role": "user" | "assistant", "content": str | [part, ...]}
# where part is {"type": "text", "text": str}
#           or  {"type": "image", "media_type": "image/png", "data": <base64 str>}

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Words in an API error that show it is about the requested output format / JSON schema
# (as opposed to, say, the prompt being too long or an unreadable image).
_FORMAT_ERROR_HINTS = (
    "response_format",
    "text.format",
    "output_config",
    "outputconfig",
    "output_format",
    "textformat",
    "json_schema",
    "schema",
    "structured output",
    "structured_output",
)

# Consecutive replies that didn't match the schema, on an endpoint where native structured
# output never worked, before the client concludes the endpoint ignores the schema.
_MAX_NATIVE_MISSES = 3


class NativeStructuredFailed(Exception):
    """Raised by a client when native structured output can't be used for a request.

    permanent=True means the endpoint doesn't support it at all, so the client stops trying.
    """

    def __init__(self, reason: str, permanent: bool = False):
        super().__init__(reason)
        self.permanent = permanent


def is_output_format_error(*details) -> bool:
    """True if an API error's details (param, message, ...) point at the output format/schema."""
    text = " ".join(str(d) for d in details if d).lower()
    return any(hint in text for hint in _FORMAT_ERROR_HINTS)


_INT = re.compile(r"\d[\d,]*")
_OUTPUT_LIMIT_HINTS = ("max_tokens", "maxtokens", "max tokens", "maximum tokens", "output tokens")


def output_limit_from_error(message: str | None, requested: int) -> int | None:
    """If an API error says the requested output limit is above the model's maximum (e.g.
    "max_tokens: 64000 > 32000, which is the maximum allowed ..."), return that maximum."""
    if not message or not requested:
        return None
    if not any(hint in message.lower() for hint in _OUTPUT_LIMIT_HINTS):
        return None
    numbers = [int(n.replace(",", "")) for n in _INT.findall(message)]
    smaller = [n for n in numbers if 1024 <= n < requested]
    return max(smaller) if smaller else None


def parse_native(schema: type[T], text: str) -> T:
    """Validate a native structured-output reply locally. A reply that doesn't match raises
    NativeStructuredFailed (not permanent), so this request falls back to JSON-in-prompt mode."""
    try:
        return schema.model_validate_json(text)
    except ValidationError:
        pass
    try:
        return parse_into(schema, text)  # tolerate code fences or prose around the JSON
    except ValueError as e:  # includes pydantic.ValidationError
        raise NativeStructuredFailed(f"reply did not match the schema: {e}") from e


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_part(data_b64: str, media_type: str = "image/png") -> dict:
    if isinstance(data_b64, str) and data_b64.startswith("data:") and "," in data_b64:
        header, data_b64 = data_b64.split(",", 1)
        media_type = header[5:].split(";")[0] or media_type
    return {"type": "image", "media_type": media_type, "data": "".join(data_b64.split())}  # no newlines


def normalize_messages(messages) -> list[dict]:
    """Accept a string, or a list of {"role", "content"} dicts, and return neutral messages."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            raise LLMConfigError("Pass system prompts with system=..., not as a message")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                t = p.get("type")
                if t == "text":
                    parts.append(text_part(p.get("text", "")))
                elif t == "image":
                    parts.append(image_part(p["data"], p.get("media_type", "image/png")))
                elif t == "image_url":  # OpenAI-style data URL
                    url = p["image_url"]["url"] if isinstance(p.get("image_url"), dict) else p["image_url"]
                    parts.append(image_part(url))
                else:
                    raise LLMConfigError(f"Unsupported message part type: {t}")
            content = parts
        out.append({"role": role, "content": content})
    return out


def content_text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p["text"] for p in content if p.get("type") == "text")


def strip_think(text: str | None) -> str:
    """Drop inline <think>...</think> reasoning that some local models emit in content,
    including an unclosed leading <think> block (the reply was cut off while reasoning)."""
    if not text:
        return ""
    text = _THINK.sub("", text).strip()
    if text.startswith("<think>") and "</think>" not in text:
        return ""
    return text


class LLMClient(ABC):
    """One model on one endpoint. Use get_client() to create."""

    def __init__(self, spec: ModelSpec, *, max_output_tokens: int | None = None, reasoning_effort: str | None = None):
        self.spec = spec
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self._native_structured: bool | None = None
        self._native_misses = 0

    @property
    def model(self) -> str:
        return self.spec.model

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} {self.spec.id}>"

    # ----- public API -----------------------------------------------------------

    def complete(self, messages, *, system: str | None = None, max_tokens: int | None = None) -> str:
        """Plain-text completion."""
        return self._complete_text(system, normalize_messages(messages), max_tokens)

    def complete_structured(
        self, messages, schema: type[T], *, system: str | None = None, max_tokens: int | None = None
    ) -> T:
        """Completion parsed into the pydantic model `schema`.

        Uses the provider's native JSON-schema output when available, otherwise asks for
        JSON in the prompt and validates/retries.
        """
        msgs = normalize_messages(messages)
        if self._native_structured is not False:
            try:
                result = self._complete_native_structured(system, msgs, schema, max_tokens)
                self._native_structured = True
                self._native_misses = 0
                return result
            except NativeStructuredFailed as e:
                reason = " ".join(str(e).split())[:160]
                if not e.permanent:
                    self._native_misses += 1
                    if self._native_structured is None and self._native_misses >= _MAX_NATIVE_MISSES:
                        e.permanent = True  # never worked here: the endpoint ignores the schema
                if e.permanent:
                    self._native_structured = False
                    log.warning(
                        "%s: native structured output unavailable (%s); using JSON-in-prompt mode",
                        self.spec.id, reason,
                    )
                else:
                    log.warning("%s: structured output attempt failed (%s); retrying in JSON-in-prompt mode", self.spec.id, reason)
        return complete_via_prompt(self, msgs, schema, system, max_tokens)

    # ----- provider hooks ---------------------------------------------------------

    @abstractmethod
    def _complete_text(self, system: str | None, messages: list[dict], max_tokens: int | None) -> str:
        ...

    def _complete_native_structured(self, system, messages, schema: type[T], max_tokens) -> T:
        raise NativeStructuredFailed("not implemented for this provider", permanent=True)


# ----- factory -----------------------------------------------------------------------

_CACHE: dict = {}
_LOCK = threading.Lock()

# Environment variables the clients read when they are constructed. They are part of the cache
# key so that changing one (e.g. in a long-lived GUI process) gives a new client.
_CLIENT_ENV = (
    "CELLVOYAGER_OPENAI_API",
    "CELLVOYAGER_LLM_TIMEOUT",
    "CELLVOYAGER_ANTHROPIC_FALLBACKS",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_PROFILE",
)


def _env_int(name: str) -> int | None:
    v = os.environ.get(name, "").strip()
    return int(v) if v.isdigit() else None


def clear_client_cache() -> None:
    """Forget every client get_client() has created (the next call builds a new one)."""
    with _LOCK:
        _CACHE.clear()


def get_client(
    spec: "str | ModelSpec",
    *,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> LLMClient:
    """Return a (cached) client for a model spec such as 'bedrock/anthropic.claude-sonnet-5-5'.

    max_output_tokens / reasoning_effort default to CELLVOYAGER_MAX_OUTPUT_TOKENS /
    CELLVOYAGER_REASONING_EFFORT when set; otherwise each provider's default applies.
    """
    spec = parse_model_spec(spec, base_url)
    if max_output_tokens is None:
        max_output_tokens = _env_int("CELLVOYAGER_MAX_OUTPUT_TOKENS")
    if reasoning_effort is None:
        reasoning_effort = os.environ.get("CELLVOYAGER_REASONING_EFFORT") or None
    key = (
        spec,
        spec.resolved_base_url(),  # may come from the environment (e.g. OPENAI_COMPATIBLE_BASE_URL)
        max_output_tokens,
        reasoning_effort,
        tuple(os.environ.get(name) for name in _CLIENT_ENV),
    )
    with _LOCK:
        client = _CACHE.get(key)
        if client is None:
            kwargs = dict(max_output_tokens=max_output_tokens, reasoning_effort=reasoning_effort)
            if spec.provider in ("openai", "ollama", "moonshot", "openai-compatible"):
                from cellvoyager.llm.openai_client import OpenAIClient

                client = OpenAIClient(spec, **kwargs)
            elif spec.provider == "anthropic" or spec.bedrock_endpoint == "mantle":
                from cellvoyager.llm.anthropic_client import AnthropicClient

                client = AnthropicClient(spec, **kwargs)
            elif spec.provider == "bedrock":
                from cellvoyager.llm.bedrock_client import BedrockConverseClient

                client = BedrockConverseClient(spec, **kwargs)
            else:  # pragma: no cover - parse_model_spec rejects unknown providers
                raise LLMConfigError(f"Unknown provider: {spec.provider}")
            _CACHE[key] = client
        return client
