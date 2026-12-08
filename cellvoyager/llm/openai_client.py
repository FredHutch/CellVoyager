"""OpenAI and OpenAI-compatible endpoints (Ollama, Moonshot, vLLM, LM Studio, gateways).

The public OpenAI API uses the Responses API. Other servers use Chat Completions, which
is what OpenAI-compatible servers implement most consistently. Set
CELLVOYAGER_OPENAI_API=responses|chat to override.
"""
from __future__ import annotations

import os

from cellvoyager.llm.base import (
    LLMClient,
    NativeStructuredFailed,
    content_text,
    is_output_format_error,
    parse_native,
    strip_think,
)
from cellvoyager.llm.errors import LLMConfigError, LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec


def _data_url(part: dict) -> str:
    return f"data:{part['media_type']};base64,{part['data']}"


def responses_text(resp) -> str:
    """The answer text of a Responses API response.

    Unlike resp.output_text, this leaves out "commentary" messages (progress notes some models
    write between tool calls) when the response also has a final answer."""
    final, every = [], []
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", None) != "message":
            continue
        for c in getattr(item, "content", None) or []:
            if getattr(c, "type", None) == "output_text" and getattr(c, "text", None):
                every.append(c.text)
                if getattr(item, "phase", None) in (None, "final_answer"):
                    final.append(c.text)
    return "".join(final or every)


def _response_format(schema) -> dict:
    """Chat Completions response_format for a pydantic model (the SDK's strict JSON schema)."""
    from openai.lib._parsing import type_to_response_format_param

    return type_to_response_format_param(schema)


def _text_format(schema) -> dict:
    """Responses API text.format for a pydantic model."""
    try:
        from openai.lib._parsing._responses import type_to_text_format_param
    except ImportError:  # pragma: no cover - older SDK layout
        rf = _response_format(schema)["json_schema"]
        return {"type": "json_schema", "strict": True, "name": rf["name"], "schema": rf["schema"]}
    return type_to_text_format_param(schema)


class OpenAIClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import openai

        self._openai = openai
        self.client = openai.OpenAI(
            api_key=self._api_key(),
            base_url=spec.resolved_base_url(),
            timeout=float(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600")),
            max_retries=3,
        )
        override = os.environ.get("CELLVOYAGER_OPENAI_API", "").strip().lower()
        if override in ("responses", "chat"):
            self.api = override
        else:
            self.api = "responses" if spec.uses_openai_public_api else "chat"

    def _api_key(self) -> str:
        p, env = self.spec.provider, os.environ
        if p == "openai":
            key = env.get("OPENAI_API_KEY")
            if key:
                return key
            if self.spec.uses_openai_public_api:
                raise LLMConfigError(f"{self.spec.id}: OPENAI_API_KEY is not set")
            return "not-needed"
        if p == "ollama":
            return env.get("OLLAMA_API_KEY") or "ollama"
        if p == "moonshot":
            key = env.get("MOONSHOT_API_KEY")
            if not key:
                raise LLMConfigError(f"{self.spec.id}: MOONSHOT_API_KEY is not set")
            return key
        return env.get("OPENAI_COMPATIBLE_API_KEY") or "not-needed"

    # ----- message conversion -------------------------------------------------------

    @staticmethod
    def _responses_input(messages: list[dict]) -> list[dict]:
        items = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                items.append({"role": m["role"], "content": content_text(c)})
                continue
            parts = []
            for p in c:
                if p["type"] == "text":
                    parts.append({"type": "input_text", "text": p["text"]})
                else:
                    parts.append({"type": "input_image", "image_url": _data_url(p)})
            items.append({"role": m["role"], "content": parts})
        return items

    @staticmethod
    def _chat_messages(system: str | None, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": content_text(c)})
                continue
            parts = []
            for p in c:
                if p["type"] == "text":
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    parts.append({"type": "image_url", "image_url": {"url": _data_url(p)}})
            out.append({"role": m["role"], "content": parts})
        return out

    # ----- request building -------------------------------------------------------------

    def _responses_kwargs(self, system, messages, max_tokens) -> dict:
        kw = {"model": self.model, "input": self._responses_input(messages), "store": False}
        if system:
            kw["instructions"] = system
        mt = max_tokens or self.max_output_tokens
        if mt:
            kw["max_output_tokens"] = mt
        if self.reasoning_effort:
            kw["reasoning"] = {"effort": self.reasoning_effort}
        return kw

    def _chat_kwargs(self, system, messages, max_tokens) -> dict:
        kw = {"model": self.model, "messages": self._chat_messages(system, messages)}
        mt = max_tokens or self.max_output_tokens
        if mt:
            # Compatible servers widely accept max_tokens; OpenAI's own API wants max_completion_tokens.
            kw["max_completion_tokens" if self.spec.uses_openai_public_api else "max_tokens"] = mt
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return kw

    # ----- response checks ----------------------------------------------------------------

    def _check_responses(self, resp, allow_truncated: bool = True) -> str:
        """Raise for refusals, filtered, failed or (unless allow_truncated) cut-off responses;
        return the answer text."""
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "message":
                for c in getattr(item, "content", None) or []:
                    if getattr(c, "type", None) == "refusal":
                        raise LLMRefusal(f"{self.spec.id} refused: {getattr(c, 'refusal', '')}")
        text = responses_text(resp)
        if getattr(resp, "status", None) == "incomplete":
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
            if reason == "content_filter":
                raise LLMRefusal(f"{self.spec.id}: response blocked by content filter")
            if not (allow_truncated and text.strip()):
                raise LLMError(
                    f"{self.spec.id}: incomplete response ({reason}); try a larger CELLVOYAGER_MAX_OUTPUT_TOKENS"
                )
        if getattr(resp, "status", None) == "failed":
            raise LLMError(f"{self.spec.id}: response failed: {getattr(resp, 'error', None)}")
        return text

    def _check_choice(self, resp, allow_truncated: bool = True) -> str:
        """Same as _check_responses, for Chat Completions; returns the content without <think> blocks."""
        if not resp.choices:
            raise LLMError(f"{self.spec.id}: empty response")
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMRefusal(f"{self.spec.id} refused: {choice.message.refusal}")
        if choice.finish_reason == "content_filter":
            raise LLMRefusal(f"{self.spec.id}: response blocked by content filter")
        text = strip_think(choice.message.content)
        if choice.finish_reason == "length" and not (allow_truncated and text):
            raise LLMError(
                f"{self.spec.id}: output hit the token limit before the answer was complete; raise "
                "CELLVOYAGER_MAX_OUTPUT_TOKENS (or the server's output/context limit)"
            )
        return text

    # ----- LLMClient hooks ------------------------------------------------------------------

    def _complete_text(self, system, messages, max_tokens) -> str:
        if self.api == "responses":
            resp = self.client.responses.create(**self._responses_kwargs(system, messages, max_tokens))
            return self._check_responses(resp)
        resp = self.client.chat.completions.create(**self._chat_kwargs(system, messages, max_tokens))
        return self._check_choice(resp)

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        # create(), not parse(): parse() validates the JSON before the finish reason can be
        # checked, so a refusal or a reply cut off at the token limit would look like bad JSON.
        oa = self._openai
        try:
            if self.api == "responses":
                kw = self._responses_kwargs(system, messages, max_tokens)
                kw["text"] = {"format": _text_format(schema)}
                resp = self.client.responses.create(**kw)
                text = self._check_responses(resp, allow_truncated=False)
            else:
                kw = self._chat_kwargs(system, messages, max_tokens)
                kw["response_format"] = _response_format(schema)
                resp = self.client.chat.completions.create(**kw)
                text = self._check_choice(resp, allow_truncated=False)
        except (oa.BadRequestError, oa.UnprocessableEntityError, oa.NotFoundError) as e:
            if is_output_format_error(getattr(e, "param", None), getattr(e, "message", None)):
                raise NativeStructuredFailed(f"{type(e).__name__}: {e}", permanent=True) from e
            raise  # e.g. context length exceeded or a missing model: not a structured-output problem
        except oa.ContentFilterFinishReasonError as e:  # raised by SDK parse helpers
            raise LLMRefusal(f"{self.spec.id}: response blocked by content filter") from e
        except oa.LengthFinishReasonError as e:
            raise LLMError(
                f"{self.spec.id}: output hit the token limit before the JSON was complete; "
                "raise CELLVOYAGER_MAX_OUTPUT_TOKENS"
            ) from e
        return parse_native(schema, text)
