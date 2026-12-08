"""Streaming requests and output-token limits for the Anthropic and Bedrock Converse clients."""
import json

import pytest
from pydantic import BaseModel

from cellvoyager.llm import LLMError, get_client
from cellvoyager.llm.base import output_limit_from_error
from tests.conftest import Recorder, use_real_converse_stream


class Plan(BaseModel):
    hypothesis: str
    analysis_plan: list[str]


PLAN = {"hypothesis": "h", "analysis_plan": ["a"]}


def _message(text, stop="end_turn"):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": [{"type": "text", "text": text}], "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _anthropic(monkeypatch, rec, model="anthropic/claude-sonnet-4-6"):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm = get_client(model)
    llm.client = anthropic.Anthropic(
        api_key="sk-ant-test", http_client=anthropic.DefaultHttpxClient(transport=rec.transport()), max_retries=0
    )
    return llm


def _converse(monkeypatch, model="bedrock/us.anthropic.claude-sonnet-4-6"):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    llm = get_client(model)
    use_real_converse_stream(llm)
    return llm


def _validation_error(message, operation="ConverseStream"):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": "ValidationException", "Message": message}}, operation)


# ----- helper ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message, requested, expected",
    [
        ("max_tokens: 64000 > 32000, which is the maximum allowed number of output tokens for claude-opus-4-1-20250805", 64000, 32000),
        ("The maximum tokens you requested (64000) exceeds the model limit of 8,192.", 64000, 8192),
        ("Error code: 400 - max_tokens: 64000 > 32000", 64000, 32000),
        ("prompt is too long: 250000 tokens > 200000 maximum", 64000, None),  # not about the output limit
        ("max_tokens must be at least 1", 64000, None),
        (None, 64000, None),
    ],
)
def test_output_limit_from_error(message, requested, expected):
    assert output_limit_from_error(message, requested) == expected


# ----- Anthropic --------------------------------------------------------------------------------


def test_anthropic_streams_with_64k_default(monkeypatch):
    rec = Recorder((200, _message("hello")))
    llm = _anthropic(monkeypatch, rec)
    assert llm.complete("hi") == "hello"
    body = rec.body()
    assert body["stream"] is True
    assert body["max_tokens"] == 64000


def test_anthropic_env_override_and_structured_stream(monkeypatch):
    monkeypatch.setenv("CELLVOYAGER_MAX_OUTPUT_TOKENS", "128000")
    rec = Recorder((200, _message(json.dumps(PLAN))))
    llm = _anthropic(monkeypatch, rec)
    assert llm.complete_structured("plan", Plan).hypothesis == "h"
    body = rec.body()
    assert body["stream"] is True and body["max_tokens"] == 128000
    assert body["output_config"]["format"]["type"] == "json_schema"


def test_anthropic_retries_at_the_models_output_limit_and_remembers_it(monkeypatch):
    too_many = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "max_tokens: 64000 > 32000, which is the maximum allowed number of output tokens for claude-opus-4-1-20250805",
        },
    }
    rec = Recorder((400, too_many), (200, _message("first")), (200, _message("second")))
    llm = _anthropic(monkeypatch, rec, "anthropic/claude-opus-4-1")
    assert llm.complete("q1") == "first"
    assert llm.complete("q2") == "second"
    assert [rec.body(i)["max_tokens"] for i in range(3)] == [64000, 32000, 32000]


def test_anthropic_other_400s_still_raise(monkeypatch):
    import anthropic

    err = {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long: 250000 tokens > 200000 maximum"}}
    llm = _anthropic(monkeypatch, Recorder((400, err)))
    with pytest.raises(anthropic.BadRequestError):
        llm.complete("q")


# ----- Bedrock Converse -------------------------------------------------------------------------


def _events(*texts, stop="end_turn"):
    events = [{"messageStart": {"role": "assistant"}}]
    events.append({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"redactedContent": b"x"}}}})
    for t in texts:
        events.append({"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": t}}})
    events += [{"contentBlockStop": {"contentBlockIndex": 1}}, {"messageStop": {"stopReason": stop}},
               {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 3}, "metrics": {"latencyMs": 1}}}]
    return {"stream": events}


def test_converse_streams_and_joins_deltas(monkeypatch):
    llm = _converse(monkeypatch)
    calls = []

    def fake_stream(**kw):
        calls.append(kw)
        return _events("Hel", "lo ", "there")

    monkeypatch.setattr(llm.client, "converse_stream", fake_stream, raising=False)
    monkeypatch.setattr(llm.client, "converse", lambda **kw: pytest.fail("should stream"))
    assert llm.complete("hi") == "Hello there"
    assert calls[0]["inferenceConfig"] == {"maxTokens": 64000}


def test_converse_ergo_default_is_64k(monkeypatch):
    llm = _converse(monkeypatch, "bedrock/us.amazon.ergo-1.0")
    calls = []
    monkeypatch.setattr(llm.client, "converse_stream", lambda **kw: calls.append(kw) or _events("ok"), raising=False)
    llm.complete("hi")
    assert calls[0]["inferenceConfig"] == {"maxTokens": 64000}


def test_converse_streamed_structured_truncation_is_an_error(monkeypatch):
    llm = _converse(monkeypatch)
    monkeypatch.setattr(llm.client, "converse_stream", lambda **kw: _events('{"hypo', stop="max_tokens"), raising=False)
    with pytest.raises(LLMError, match="CELLVOYAGER_MAX_OUTPUT_TOKENS"):
        llm.complete_structured("plan", Plan)


def test_converse_falls_back_when_streaming_is_unsupported(monkeypatch):
    llm = _converse(monkeypatch)

    def no_stream(**kw):
        raise _validation_error("The model is unsupported for streaming.")

    non_streaming = []
    monkeypatch.setattr(llm.client, "converse_stream", no_stream, raising=False)
    monkeypatch.setattr(
        llm.client, "converse",
        lambda **kw: non_streaming.append(kw) or {"output": {"message": {"content": [{"text": "ok"}]}}, "stopReason": "end_turn"},
    )
    assert llm.complete("a") == "ok"
    assert llm.complete("b") == "ok"
    assert len(non_streaming) == 2 and llm._streaming is False


def test_converse_retries_at_the_models_output_limit(monkeypatch):
    llm = _converse(monkeypatch)
    calls = []

    def fake_stream(**kw):
        calls.append(kw["inferenceConfig"]["maxTokens"])
        if len(calls) == 1:
            raise _validation_error("The maximum tokens you requested exceeds the model limit of 32000.")
        return _events("ok")

    monkeypatch.setattr(llm.client, "converse_stream", fake_stream, raising=False)
    assert llm.complete("a") == "ok"
    assert llm.complete("b") == "ok"
    assert calls == [64000, 32000, 32000]
