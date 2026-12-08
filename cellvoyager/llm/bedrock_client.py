"""Amazon Bedrock Converse API (bedrock-runtime): Claude inference profiles, Amazon Ergo,
and any other model Bedrock serves through Converse."""
from __future__ import annotations

import base64
import json
import logging
import os

from cellvoyager.llm.base import (
    LLMClient,
    NativeStructuredFailed,
    content_text,
    is_output_format_error,
    output_limit_from_error,
    parse_native,
    strip_think,
)
from cellvoyager.llm.errors import LLMConfigError, LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec, aws_region
from cellvoyager.llm.structured import schema_name, strict_json_schema

log = logging.getLogger("cellvoyager.llm")

# Default maxTokens by model family (substring of the model ID). Other models use their own default.
# Requests are streamed (ConverseStream), so a large ceiling can't run into the read timeout, and
# you only pay for the tokens actually generated. Ergo always reasons, and its reasoning counts
# against maxTokens.
_DEFAULT_MAX_TOKENS = {"anthropic.claude": 64000, "amazon.ergo": 64000}
_REFUSAL_STOPS = {"guardrail_intervened", "content_filtered"}
_TRUNCATED_STOPS = {"max_tokens", "model_context_window_exceeded"}


def _default_max_tokens(model: str) -> int | None:
    return next((n for family, n in _DEFAULT_MAX_TOKENS.items() if family in model), None)


class BedrockConverseClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import boto3
        from botocore.config import Config

        region = aws_region()
        if not region:
            raise LLMConfigError(f"{spec.id}: no AWS region (set AWS_REGION or a region in your AWS profile)")
        self._botocore_exceptions = __import__("botocore.exceptions", fromlist=["ClientError"])
        self.client = boto3.session.Session().client(
            "bedrock-runtime",
            region_name=region,
            endpoint_url=spec.base_url,
            # With streaming the read timeout applies between chunks. The first structured-output
            # request with a new schema can take ~90 s to compile before the first chunk.
            config=Config(
                read_timeout=int(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600")),
                connect_timeout=15,
                retries={"max_attempts": 6, "mode": "adaptive"},
            ),
        )
        self._streaming = True  # turned off for a model that doesn't support ConverseStream
        self._output_cap: int | None = None  # the model's real output limit, once an error reveals it

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": [{"text": content_text(c) or " "}]})
                continue
            blocks = []
            for p in c:
                if p["type"] == "text":
                    blocks.append({"text": p["text"]})
                else:
                    fmt = p["media_type"].split("/")[-1].replace("jpg", "jpeg")
                    blocks.append({"image": {"format": fmt, "source": {"bytes": base64.b64decode(p["data"])}}})
            out.append({"role": m["role"], "content": blocks})
        return out

    def _request(self, system, messages, max_tokens, output_format: dict | None = None) -> dict:
        kw: dict = {"modelId": self.model, "messages": self._convert(messages)}
        if system:
            kw["system"] = [{"text": system}]
        mt = max_tokens or self.max_output_tokens or _default_max_tokens(self.model)
        if mt and self._output_cap:
            mt = min(mt, self._output_cap)
        if mt:
            kw["inferenceConfig"] = {"maxTokens": mt}
        output_config: dict = {}
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
        if output_format:
            output_config["textFormat"] = output_format
        if output_config:
            kw["outputConfig"] = output_config
        resp = self._send(kw)
        stop = resp.get("stopReason")
        if stop in _REFUSAL_STOPS:
            raise LLMRefusal(f"{self.spec.id}: response blocked ({stop})")
        return resp

    def _send(self, kw: dict) -> dict:
        """Send a Converse request, streamed where the model supports it. If the model's output
        limit is below maxTokens, retry once at that limit and remember it."""
        exc = self._botocore_exceptions
        try:
            return self._converse(kw)
        except exc.ClientError as e:
            error = e.response.get("Error", {})
            if error.get("Code") != "ValidationException":
                raise
            message = error.get("Message") or ""
            requested = kw.get("inferenceConfig", {}).get("maxTokens")
            cap = output_limit_from_error(message, requested) if requested else None
            if cap is not None:
                log.warning("%s: model allows at most %d output tokens; using that limit", self.spec.id, cap)
                self._output_cap = cap
                return self._converse({**kw, "inferenceConfig": {**kw["inferenceConfig"], "maxTokens": cap}})
            if self._streaming and "stream" in message.lower():
                log.warning("%s: streaming isn't supported; using non-streaming Converse", self.spec.id)
                self._streaming = False
                return self._converse(kw)
            raise

    def _converse(self, kw: dict) -> dict:
        """ConverseStream, collected into the same shape converse() returns. Streaming keeps a
        long generation from running into the read timeout."""
        if not self._streaming:
            return self.client.converse(**kw)
        resp = self.client.converse_stream(**kw)
        text, stop, usage = [], None, None
        for event in resp["stream"]:
            if "contentBlockDelta" in event:
                delta = event["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    text.append(delta["text"])
            elif "messageStop" in event:
                stop = event["messageStop"].get("stopReason")
            elif "metadata" in event:
                usage = event["metadata"].get("usage")
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "".join(text)}]}},
            "stopReason": stop,
            "usage": usage,
        }

    @staticmethod
    def _text(resp: dict) -> str:
        blocks = resp.get("output", {}).get("message", {}).get("content", []) or []
        return "".join(b["text"] for b in blocks if "text" in b)

    def _truncated(self, stop: str, what: str = "") -> LLMError:
        if stop == "model_context_window_exceeded":
            return LLMError(f"{self.spec.id}: the conversation filled the model's context window{what}")
        return LLMError(f"{self.spec.id}: output hit maxTokens{what}; raise CELLVOYAGER_MAX_OUTPUT_TOKENS")

    def _complete_text(self, system, messages, max_tokens) -> str:
        resp = self._request(system, messages, max_tokens)
        text = strip_think(self._text(resp))
        stop = resp.get("stopReason")
        if stop in _TRUNCATED_STOPS and not text:
            raise self._truncated(stop)
        return text

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        fmt = {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": json.dumps(strict_json_schema(schema, api=True)),
                    "name": schema_name(schema),
                    "description": (schema.__doc__ or schema.__name__).strip()[:200],
                }
            },
        }
        exc = self._botocore_exceptions
        try:
            resp = self._request(system, messages, max_tokens, output_format=fmt)
        except exc.ParamValidationError as e:  # botocore too old to know outputConfig
            raise NativeStructuredFailed(str(e), permanent=True) from e
        except exc.ClientError as e:
            error = e.response.get("Error", {})
            # Only a complaint about outputConfig / the schema means structured output is
            # unsupported; other validation errors (input too long, bad image, ...) surface.
            if error.get("Code") == "ValidationException" and is_output_format_error(error.get("Message")):
                raise NativeStructuredFailed(f"ValidationException: {error.get('Message')}", permanent=True) from e
            raise
        stop = resp.get("stopReason")
        if stop in _TRUNCATED_STOPS:
            raise self._truncated(stop, " before the JSON was complete")
        return parse_native(schema, strip_think(self._text(resp)))
