"""Anthropic Messages API: the Claude API, Anthropic-compatible servers, and Claude in
Amazon Bedrock (bedrock-mantle endpoint)."""
from __future__ import annotations

import os

import logging

from cellvoyager.llm.base import (
    LLMClient,
    NativeStructuredFailed,
    content_text,
    is_output_format_error,
    output_limit_from_error,
    parse_native,
)
from cellvoyager.llm.errors import LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec, aws_region
from cellvoyager.llm.structured import strict_json_schema

log = logging.getLogger("cellvoyager.llm")

# Requests are streamed, so a large ceiling can't run into the HTTP timeout (it applies between
# chunks, not to the whole reply). You only pay for the tokens actually generated.
DEFAULT_MAX_TOKENS = 64000

# Models that take the server-side refusal fallback on the first-party API.
# With fallbacks="default" the API re-runs a declined request on a fallback model
# chosen by refusal category. Set CELLVOYAGER_ANTHROPIC_FALLBACKS=0 to turn off.
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_TRUNCATED_STOPS = {"max_tokens", "model_context_window_exceeded"}


def _output_format(schema) -> dict:
    """The output_config.format for a pydantic model, built with the SDK's own schema transform
    (the same one messages.parse() uses: unsupported keywords move into descriptions)."""
    import anthropic

    try:
        json_schema = anthropic.transform_schema(schema)
    except (AttributeError, TypeError, ValueError):  # older SDK, or a schema it can't transform
        json_schema = strict_json_schema(schema, api=True)
    return {"type": "json_schema", "schema": json_schema}


class AnthropicClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import anthropic

        self._anthropic = anthropic
        timeout = float(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600"))
        if spec.provider == "bedrock":
            # No explicit credentials or profile: the SDK then follows the standard AWS chain, the
            # same order as boto3 (Converse) uses: AWS_BEARER_TOKEN_BEDROCK, then env access keys
            # (with AWS_SESSION_TOKEN), then AWS_PROFILE / SSO / credentials file / instance roles.
            # Passing aws_profile would instead override env keys and API keys. Refreshable
            # credentials (SSO, assumed roles) are re-read on each request, so long runs keep working.
            self.client = anthropic.AnthropicBedrockMantle(
                aws_region=aws_region(),
                base_url=spec.resolved_base_url(),
                timeout=timeout,
                max_retries=3,
            )
            self.public_api = False
        else:
            client_kwargs: dict = {"timeout": timeout, "max_retries": 3}
            base_url = spec.resolved_base_url()  # --base-url or ANTHROPIC_BASE_URL, without a trailing /v1
            if base_url:
                client_kwargs["base_url"] = base_url
            self.public_api = spec.uses_anthropic_public_api
            if not self.public_api and not (
                os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            ):
                client_kwargs["api_key"] = "not-needed"  # local servers usually ignore it
            self.client = anthropic.Anthropic(**client_kwargs)
        self._output_cap: int | None = None  # the model's real output limit, once an error reveals it
        self.use_fallbacks = (
            self.public_api
            and spec.model in _FALLBACK_MODELS
            and os.environ.get("CELLVOYAGER_ANTHROPIC_FALLBACKS", "1") != "0"
        )

    # ----- request building -----------------------------------------------------------

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": content_text(c)})
                continue
            images = [
                {"type": "image", "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]}}
                for p in c
                if p["type"] == "image"
            ]
            texts = [{"type": "text", "text": p["text"]} for p in c if p["type"] == "text"]
            out.append({"role": m["role"], "content": images + texts})  # images before text
        return out

    def _kwargs(self, system, messages, max_tokens) -> dict:
        kw = {
            "model": self.model,
            "max_tokens": self._limit(max_tokens),
            "messages": self._convert(messages),
        }
        if system:
            kw["system"] = system
        if self.reasoning_effort:
            kw["output_config"] = {"effort": self.reasoning_effort}
        if self.use_fallbacks:
            kw["betas"] = [_FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    @property
    def _messages(self):
        return self.client.beta.messages if self.use_fallbacks else self.client.messages

    def _limit(self, max_tokens: int | None) -> int:
        limit = max_tokens or self.max_output_tokens or DEFAULT_MAX_TOKENS
        return min(limit, self._output_cap) if self._output_cap else limit

    def _stream(self, kwargs: dict):
        with self._messages.stream(**kwargs) as stream:
            return stream.get_final_message()

    def _send(self, kwargs: dict):
        """Stream the request and return the final message. Streaming keeps long generations
        (large max_tokens, extended thinking) from hitting the per-request HTTP timeout.
        If the model's output limit is below max_tokens (older models), retry once at that limit."""
        try:
            return self._stream(kwargs)
        except self._anthropic.BadRequestError as e:
            cap = output_limit_from_error(getattr(e, "message", None) or str(e), kwargs["max_tokens"])
            if cap is None:
                raise
            log.warning("%s: model allows at most %d output tokens; using that limit", self.spec.id, cap)
            self._output_cap = cap
            return self._stream({**kwargs, "max_tokens": cap})

    def _check(self, resp, allow_truncated: bool = False) -> str:
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None)
            explanation = getattr(details, "explanation", None)
            raise LLMRefusal(f"{self.spec.id} declined the request (category={category}): {explanation or ''}".strip())
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
        if resp.stop_reason in _TRUNCATED_STOPS and not (allow_truncated and text.strip()):
            if resp.stop_reason == "model_context_window_exceeded":
                raise LLMError(f"{self.spec.id}: the conversation filled the model's context window")
            raise LLMError(
                f"{self.spec.id}: output hit max_tokens; raise CELLVOYAGER_MAX_OUTPUT_TOKENS (currently "
                f"{self._limit(None)})"
            )
        return text

    # ----- LLMClient hooks ----------------------------------------------------------------

    def _complete_text(self, system, messages, max_tokens) -> str:
        resp = self._send(self._kwargs(system, messages, max_tokens))
        return self._check(resp, allow_truncated=True).strip()

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        an = self._anthropic
        kw = self._kwargs(system, messages, max_tokens)
        kw["output_config"] = {**kw.get("output_config", {}), "format": _output_format(schema)}
        try:
            # A plain stream, not parse(): parse() validates the JSON before the stop reason can be
            # checked, so a refusal or a reply cut off at max_tokens would look like bad JSON.
            resp = self._send(kw)
        except (an.BadRequestError, an.UnprocessableEntityError) as e:
            if is_output_format_error(getattr(e, "message", None)):
                raise NativeStructuredFailed(f"{type(e).__name__}: {e}", permanent=True) from e
            raise  # e.g. prompt too long: not a structured-output problem
        text = self._check(resp)  # refusal -> LLMRefusal; max_tokens -> LLMError
        return parse_native(schema, text)
