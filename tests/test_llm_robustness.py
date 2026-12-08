"""Regression tests for the LLM layer review: stop reasons on the structured path, which errors
turn off native structured output, Chat Completions truncation, schema handling, endpoint URLs,
the client cache, the Claude Code env, and the research step."""
import json
import logging
from types import SimpleNamespace
from typing import Optional

import pytest
from pydantic import BaseModel, Field

from cellvoyager.llm import (
    LLMClient,
    LLMError,
    LLMRefusal,
    clear_client_cache,
    get_client,
    parse_model_spec,
)
from cellvoyager.llm.base import is_output_format_error, strip_think
from cellvoyager.llm.claude_code import claude_code_settings
from cellvoyager.llm.spec import resolve_execution_spec
from cellvoyager.llm.structured import schema_instructions, strict_json_schema
from tests.conftest import Recorder
from tests.test_clients import (
    PLAN_JSON,
    PNG,
    Plan,
    _anthropic,
    _chat_body,
    _converse_client,
    _converse_resp,
    _message,
    _openai,
    _responses_body,
)

TRUNCATED = '{"hypothesis": "h", "analysis_pl'


# ----- Anthropic: structured output stop reasons -------------------------------------------------


@pytest.mark.parametrize("base_url", [None, "http://gw.local"])  # Claude API and a compatible server
def test_anthropic_structured_max_tokens_is_a_clear_error(monkeypatch, base_url):
    rec = Recorder((200, _message(TRUNCATED, stop="max_tokens", model="claude-sonnet-4-6")))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch, base_url=base_url)
    with pytest.raises(LLMError, match="CELLVOYAGER_MAX_OUTPUT_TOKENS") as err:
        llm.complete_structured("plan", Plan)
    assert err.type is LLMError  # not StructuredOutputError after paid prompt-JSON retries
    assert len(rec.requests) == 1
    assert llm._native_structured is not False


def test_anthropic_structured_refusal_with_partial_text(monkeypatch):
    rec = Recorder((200, _message("I can't help with", stop="refusal", model="claude-sonnet-4-6")))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    with pytest.raises(LLMRefusal):
        llm.complete_structured("plan", Plan)
    assert len(rec.requests) == 1


def test_anthropic_context_window_stop(monkeypatch):
    rec = Recorder(
        (200, _message("", stop="model_context_window_exceeded", model="claude-sonnet-4-6")),
        (200, _message("partial", stop="model_context_window_exceeded", model="claude-sonnet-4-6")),
    )
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    with pytest.raises(LLMError, match="context window"):
        llm.complete_structured("plan", Plan)
    assert llm.complete("go on") == "partial"  # plain text keeps what was written


def test_anthropic_structured_request_shape(monkeypatch):
    monkeypatch.setenv("CELLVOYAGER_REASONING_EFFORT", "low")
    rec = Recorder((200, _message(json.dumps(PLAN_JSON), model="claude-sonnet-4-6")))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    assert llm.complete_structured("plan", Plan) == Plan(**PLAN_JSON)
    output_config = rec.body()["output_config"]
    assert output_config["effort"] == "low"
    assert output_config["format"]["type"] == "json_schema"
    assert output_config["format"]["schema"]["additionalProperties"] is False


def test_anthropic_structured_keeps_fallbacks_beta(monkeypatch):
    rec = Recorder((200, _message(json.dumps(PLAN_JSON))))
    llm = _anthropic("anthropic/claude-sonnet-5-5", rec, monkeypatch)
    assert llm.complete_structured("plan", Plan).hypothesis == "h"
    assert "server-side-fallback-2026-07-01" in rec.requests[0].headers.get("anthropic-beta", "")
    body = rec.body()
    assert body["fallbacks"] == "default"
    assert body["output_config"]["format"]["type"] == "json_schema"


def test_anthropic_prompt_too_long_keeps_native_mode(monkeypatch):
    import anthropic

    err = {"type": "error", "error": {"type": "invalid_request_error",
                                      "message": "prompt is too long: 1204512 tokens > 1000000 maximum"}}
    rec = Recorder((400, err), (200, _message(json.dumps(PLAN_JSON), model="claude-sonnet-4-6")))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    with pytest.raises(anthropic.BadRequestError):
        llm.complete_structured("very long", Plan)
    assert len(rec.requests) == 1
    assert llm._native_structured is None
    llm.complete_structured("short", Plan)
    assert "format" in rec.body()["output_config"]


# ----- OpenAI Responses API -----------------------------------------------------------------------


def _incomplete(text, reason="max_output_tokens"):
    body = _responses_body(text)
    body["status"] = "incomplete"
    body["incomplete_details"] = {"reason": reason}
    return body


def test_responses_structured_truncated(monkeypatch):
    rec = Recorder((200, _incomplete(TRUNCATED)))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    with pytest.raises(LLMError, match="CELLVOYAGER_MAX_OUTPUT_TOKENS") as err:
        llm.complete_structured("plan", Plan)
    assert err.type is LLMError
    assert len(rec.requests) == 1
    assert rec.body()["text"]["format"]["type"] == "json_schema"


def test_responses_structured_refusal(monkeypatch):
    body = _responses_body("x")
    body["output"][0]["content"] = [{"type": "refusal", "refusal": "no"}]
    rec = Recorder((200, body))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    with pytest.raises(LLMRefusal):
        llm.complete_structured("plan", Plan)
    assert len(rec.requests) == 1


def test_responses_answer_leaves_out_commentary(monkeypatch):
    body = _responses_body(json.dumps(PLAN_JSON))
    body["output"][0]["phase"] = "final_answer"
    commentary = dict(body["output"][0], id="msg_0", phase="commentary",
                      content=[{"type": "output_text", "text": "Let me think. ", "annotations": []}])
    body["output"].insert(0, commentary)
    rec = Recorder((200, body), (200, body))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    assert llm.complete_structured("plan", Plan) == Plan(**PLAN_JSON)
    assert llm.complete("plan") == json.dumps(PLAN_JSON)


def test_openai_context_length_400_keeps_native_mode(monkeypatch):
    import openai

    err = {"error": {"message": "Your input exceeds the context window of this model.",
                     "type": "invalid_request_error", "code": "context_length_exceeded", "param": "input"}}
    rec = Recorder((400, err), (200, _responses_body(json.dumps(PLAN_JSON))))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    with pytest.raises(openai.BadRequestError):
        llm.complete_structured("very long", Plan)
    assert len(rec.requests) == 1
    assert llm._native_structured is None
    assert llm.complete_structured("short", Plan).hypothesis == "h"
    assert rec.body()["text"]["format"]["type"] == "json_schema"


def test_openai_schema_400_switches_to_prompt_mode(monkeypatch):
    err = {"error": {"message": "Invalid schema for response_format 'Plan'.", "type": "invalid_request_error",
                     "code": "invalid_json_schema", "param": "text.format.schema"}}
    rec = Recorder((400, err), (200, _responses_body(json.dumps(PLAN_JSON))))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    assert llm.complete_structured("plan", Plan).hypothesis == "h"
    assert llm._native_structured is False
    assert "text" not in rec.body(1)


def test_reply_not_matching_schema_falls_back_for_that_call_only(monkeypatch):
    rec = Recorder(
        (200, _responses_body("Sure! Here is the plan.")),  # native reply that ignored the schema
        (200, _responses_body(json.dumps(PLAN_JSON))),  # JSON-in-prompt retry
        (200, _responses_body(json.dumps(PLAN_JSON))),  # next call: native again
    )
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    llm.complete_structured("plan", Plan)
    assert "text" in rec.body(0) and "text" not in rec.body(1)
    assert llm._native_structured is None
    llm.complete_structured("plan", Plan)
    assert "text" in rec.body(2)
    assert llm._native_structured is True


def test_endpoint_that_always_ignores_the_schema_is_given_up_on(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://vllm:8000/v1")
    prose, good = (200, _chat_body("Here you go, no JSON")), (200, _chat_body(json.dumps(PLAN_JSON)))
    rec = Recorder(*[prose, good] * 3, good)
    llm = _openai("openai-compatible/m", rec, monkeypatch)
    for _ in range(3):
        assert llm.complete_structured("plan", Plan).hypothesis == "h"
    assert llm._native_structured is False
    llm.complete_structured("plan", Plan)
    assert "response_format" not in rec.body()
    assert len(rec.requests) == 7


# ----- OpenAI-compatible Chat Completions --------------------------------------------------------


def test_chat_structured_content_filter_is_refusal(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://azure.local/openai/v1")
    rec = Recorder((200, _chat_body(None, "content_filter")))
    llm = _openai("openai-compatible/gpt-4o", rec, monkeypatch)
    with pytest.raises(LLMRefusal):
        llm.complete_structured("plan", Plan)
    assert rec.body()["response_format"]["type"] == "json_schema"


def test_chat_structured_cut_off(monkeypatch):
    rec = Recorder((200, _chat_body(TRUNCATED, "length")))
    llm = _openai("ollama/qwen3", rec, monkeypatch)
    with pytest.raises(LLMError, match="CELLVOYAGER_MAX_OUTPUT_TOKENS") as err:
        llm.complete_structured("plan", Plan)
    assert err.type is LLMError
    assert len(rec.requests) == 1


@pytest.mark.parametrize("content", [None, "", "<think>\nThe user wants me to fix the import. First I"])
def test_chat_text_cut_off_before_any_answer(monkeypatch, content):
    rec = Recorder((200, _chat_body(content, "length")))
    llm = _openai("ollama/qwen3", rec, monkeypatch)
    with pytest.raises(LLMError, match="token limit"):
        llm.complete("fix this code")


def test_chat_text_cut_off_answer_is_returned(monkeypatch):
    rec = Recorder((200, _chat_body("<think>ok</think>partial answer", "length")))
    llm = _openai("ollama/qwen3", rec, monkeypatch)
    assert llm.complete("q") == "partial answer"


def test_strip_think():
    assert strip_think("<think>a</think>answer") == "answer"
    assert strip_think("  <think>unfinished reasoning") == ""
    assert strip_think("<think>a</think>\n<think>b") == ""
    assert strip_think("an answer that mentions <think>") == "an answer that mentions <think>"
    assert strip_think(None) == ""


def test_output_format_error_detection():
    assert is_output_format_error("response_format", "json_schema not supported")
    assert is_output_format_error(None, "output_config: Extra inputs are not permitted")
    assert is_output_format_error("This model doesn't support the outputConfig.textFormat field.")
    assert not is_output_format_error("input", "Your input exceeds the context window of this model.")
    assert not is_output_format_error("Input is too long for requested model.")
    assert not is_output_format_error(None, "Could not process image")


# ----- Bedrock Converse ---------------------------------------------------------------------------


def test_converse_input_too_long_keeps_native_mode(monkeypatch):
    from botocore.exceptions import ClientError

    llm, stub = _converse_client(monkeypatch)
    stub.add_client_error(
        "converse", service_error_code="ValidationException", service_message="Input is too long for requested model."
    )
    with stub, pytest.raises(ClientError, match="too long"):
        llm.complete_structured("x", Plan)
    assert llm._native_structured is None


def test_converse_truncation_stops(monkeypatch):
    llm, _ = _converse_client(monkeypatch)
    monkeypatch.setattr(llm.client, "converse", lambda **kw: _converse_resp(TRUNCATED, stop="max_tokens"))
    with pytest.raises(LLMError, match="maxTokens"):
        llm.complete_structured("plan", Plan)
    monkeypatch.setattr(llm.client, "converse", lambda **kw: _converse_resp("", stop="model_context_window_exceeded"))
    with pytest.raises(LLMError, match="context window"):
        llm.complete("x")


def test_converse_schema_moves_unsupported_keywords(monkeypatch):
    class Step(BaseModel):
        name: str = Field(min_length=1, description="step name")
        n: int = Field(ge=0)

    llm, _ = _converse_client(monkeypatch)
    captured = {}

    def fake_converse(**kw):
        captured.update(kw)
        return _converse_resp(json.dumps({"name": "a", "n": 1}))

    monkeypatch.setattr(llm.client, "converse", fake_converse)
    assert llm.complete_structured("step", Step).n == 1
    schema = json.loads(captured["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    name, n = schema["properties"]["name"], schema["properties"]["n"]
    assert "minLength" not in name and name["description"].startswith("step name") and "minLength: 1" in name["description"]
    assert "minimum" not in n and "minimum: 0" in n["description"]


# ----- JSON schema and the prompt-JSON fallback --------------------------------------------------


def test_strict_schema_keeps_properties_named_like_keywords():
    class Figure(BaseModel):
        title: str
        default: bool = False
        caption: str

    s = strict_json_schema(Figure)
    assert list(s["properties"]) == ["title", "default", "caption"]
    assert s["required"] == ["title", "default", "caption"]
    assert "title" not in s  # the schema's own title keyword is still removed
    assert "title" not in s["properties"]["title"] and "default" not in s["properties"]["default"]
    assert '"caption"' in schema_instructions(Figure) and '"title"' in schema_instructions(Figure)


def test_strict_schema_nested_models():
    class Step(BaseModel):
        title: str
        default: int = 0

    class Outer(BaseModel):
        steps: list[Step]
        best: Optional[Step] = None

    s = strict_json_schema(Outer)
    step = s["$defs"]["Step"]
    assert list(step["properties"]) == ["title", "default"] and step["required"] == ["title", "default"]
    assert step["additionalProperties"] is False and "title" not in step
    assert s["required"] == ["steps", "best"]
    assert "default" not in s["properties"]["best"]


class ScriptedLLM(LLMClient):
    """No native structured output, so complete_structured uses JSON-in-prompt mode."""

    def __init__(self, replies):
        super().__init__(parse_model_spec("ollama/fake"))
        self.replies = list(replies)
        self.calls = []

    def _complete_text(self, system, messages, max_tokens):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_prompt_json_retry_after_empty_reply():
    llm = ScriptedLLM(["", "", json.dumps(PLAN_JSON)])
    assert llm.complete_structured("plan", Plan).hypothesis == "h"
    assert llm.calls[0] == [{"role": "user", "content": "plan"}]
    retry = llm.calls[1]
    assert [m["role"] for m in retry] == ["user"]  # no empty assistant turn
    assert retry[0]["content"].startswith("plan\n\n") and "empty" in retry[0]["content"]
    assert llm.calls[2] == retry  # the note isn't repeated


def test_prompt_json_retry_after_empty_reply_with_image():
    from cellvoyager.llm import image_part, text_part

    llm = ScriptedLLM(["", json.dumps(PLAN_JSON)])
    llm.complete_structured([{"role": "user", "content": [text_part("plan"), image_part(PNG)]}], Plan)
    parts = llm.calls[1][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image", "text"] and "empty" in parts[-1]["text"]
    assert len(llm.calls[0][0]["content"]) == 2  # the caller's message is not modified


def test_prompt_json_retry_shows_invalid_reply():
    llm = ScriptedLLM(["not json", json.dumps(PLAN_JSON)])
    llm.complete_structured("plan", Plan)
    retry = llm.calls[1]
    assert [m["role"] for m in retry] == ["user", "assistant", "user"]
    assert retry[1]["content"] == "not json" and "not valid" in retry[2]["content"]


# ----- Endpoint URLs ------------------------------------------------------------------------------


@pytest.mark.parametrize("url", ["https://gw.example.com/v1", "https://gw.example.com/v1/"])
def test_anthropic_base_url_with_v1(monkeypatch, url):
    rec = Recorder((200, _message("ok")))
    llm = _anthropic("anthropic/claude-opus-5-5", rec, monkeypatch, base_url=url)
    assert llm.complete("hi") == "ok"
    assert str(rec.requests[0].url) == "https://gw.example.com/v1/messages"
    env, _ = claude_code_settings(parse_model_spec("anthropic/claude-opus-5-5", url))
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example.com"


def test_anthropic_env_base_url_with_v1(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:4000/v1")
    spec = parse_model_spec("anthropic/claude-sonnet-5-5")
    assert spec.resolved_base_url() == "http://localhost:4000"
    assert str(get_client(spec).client.base_url).rstrip("/") == "http://localhost:4000"
    env, _ = claude_code_settings(spec)
    assert env["ANTHROPIC_BASE_URL"] == "http://localhost:4000"


def test_mantle_base_url_with_v1(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    spec = parse_model_spec("bedrock/anthropic.claude-sonnet-5-5", "https://mantle.example.com/anthropic/v1")
    assert spec.resolved_base_url() == "https://mantle.example.com/anthropic"
    assert str(get_client(spec).client.base_url).rstrip("/") == "https://mantle.example.com/anthropic"
    env, _ = claude_code_settings(spec)
    assert env["ANTHROPIC_BEDROCK_MANTLE_BASE_URL"] == "https://mantle.example.com/anthropic"
    # Converse (bedrock-runtime) endpoint URLs are used as given.
    converse = parse_model_spec("bedrock/us.anthropic.claude-sonnet-4-6", "https://vpce.example.com/v1")
    assert converse.resolved_base_url() == "https://vpce.example.com/v1"


# ----- Client cache ---------------------------------------------------------------------------------


def test_client_cache_follows_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://old-host:8000/v1")
    a = get_client("openai-compatible/m")
    assert get_client("openai-compatible/m") is a
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://new-host:8000/v1")
    b = get_client("openai-compatible/m")
    assert b is not a and str(b.client.base_url) == "http://new-host:8000/v1/"
    monkeypatch.setenv("CELLVOYAGER_OPENAI_API", "responses")
    c = get_client("openai-compatible/m")
    assert c is not b and c.api == "responses"
    monkeypatch.setenv("CELLVOYAGER_LLM_TIMEOUT", "30")
    d = get_client("openai-compatible/m")
    assert d is not c and d.client.timeout == 30
    clear_client_cache()
    assert get_client("openai-compatible/m") is not d


def test_client_cache_anthropic_and_aws_settings(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert get_client("anthropic/claude-sonnet-5-5").use_fallbacks
    monkeypatch.setenv("CELLVOYAGER_ANTHROPIC_FALLBACKS", "0")
    assert not get_client("anthropic/claude-sonnet-5-5").use_fallbacks

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    west = get_client("bedrock/us.amazon.ergo-1.0")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    eu = get_client("bedrock/eu.amazon.ergo-1.0")
    assert eu.client.meta.region_name == "eu-west-1" and west.client.meta.region_name == "us-west-2"
    assert get_client("bedrock/us.amazon.ergo-1.0") is not west


# ----- Claude Code env and execution defaults ------------------------------------------------------


def test_claude_code_blanks_inherited_provider_switches(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_USE_ANTHROPIC_AWS", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_SOMETHING_NEW", "1")
    env, _ = claude_code_settings(parse_model_spec("ollama/glm-5.3"))
    for name in (
        "CLAUDE_CODE_USE_ANTHROPIC_AWS", "CLAUDE_CODE_USE_SOMETHING_NEW", "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
        "CLAUDE_CODE_USE_MANTLE", "CLAUDE_CODE_USE_GATEWAY",
    ):
        assert env[name] == "", name
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    env, _ = claude_code_settings(parse_model_spec("bedrock/anthropic.claude-sonnet-5-5"))
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1" and env["CLAUDE_CODE_USE_MANTLE"] == "1"
    assert env["CLAUDE_CODE_USE_ANTHROPIC_AWS"] == ""


@pytest.mark.parametrize(
    "region, geo",
    [("us-east-1", "us"), ("us-gov-west-1", "us-gov"), ("eu-central-1", "eu"), ("ap-northeast-1", "apac"),
     ("sa-east-1", "global"), ("ca-central-1", "global")],
)
def test_bedrock_execution_default_prefix_from_region(monkeypatch, region, geo):
    monkeypatch.setenv("AWS_REGION", region)
    hyp = parse_model_spec("bedrock/amazon.ergo-1.0")  # no geographic prefix
    assert resolve_execution_spec(None, None, hyp, "claude").id == f"bedrock/{geo}.anthropic.claude-sonnet-5-5"


def test_bedrock_execution_default_keeps_model_prefix(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "eu-central-1")
    hyp = parse_model_spec("bedrock/us.amazon.ergo-1.0")
    assert resolve_execution_spec(None, None, hyp, "claude").id == "bedrock/us.anthropic.claude-sonnet-5-5"


# ----- Research step --------------------------------------------------------------------------------


def _researcher(monkeypatch, sdk):
    from cellvoyager import deepresearch
    from cellvoyager.deepresearch import DeepResearcher

    monkeypatch.setattr(deepresearch, "_POLL_SECONDS", 0)
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    r = DeepResearcher(model="openai/gpt-6.2-astra")
    r._sdk = sdk
    return r


def _fake_responses_sdk(retrieve=None, cancel=None):
    cancelled = []

    def _cancel(rid):
        cancelled.append(rid)
        if cancel:
            raise cancel

    def _retrieve(rid):
        if retrieve:
            raise retrieve
        return SimpleNamespace(id=rid, status="in_progress", output=[])

    sdk = SimpleNamespace(responses=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(id="resp_1", status="queued", output=[]),
        retrieve=_retrieve,
        cancel=_cancel,
    ))
    return sdk, cancelled


def test_research_timeout_cancels_background_response(monkeypatch):
    from cellvoyager import deepresearch

    sdk, cancelled = _fake_responses_sdk()
    r = _researcher(monkeypatch, sdk)
    monkeypatch.setattr(deepresearch, "_MAX_WAIT_SECONDS", -1)
    with pytest.raises(LLMError, match="timed out"):
        r.run("q")
    assert cancelled == ["resp_1"]


@pytest.mark.parametrize("error", [KeyboardInterrupt(), ConnectionError("network down")])
def test_research_interrupt_or_poll_error_cancels(monkeypatch, error):
    sdk, cancelled = _fake_responses_sdk(retrieve=error)
    r = _researcher(monkeypatch, sdk)
    with pytest.raises(type(error)):
        r.run("q")
    assert cancelled == ["resp_1"]


def test_research_cancel_failure_keeps_original_error(monkeypatch):
    sdk, cancelled = _fake_responses_sdk(retrieve=KeyboardInterrupt(), cancel=RuntimeError("cancel failed"))
    r = _researcher(monkeypatch, sdk)
    with pytest.raises(KeyboardInterrupt):
        r.run("q")
    assert cancelled == ["resp_1"]


def test_research_foreground_fallback_is_not_retried(monkeypatch):
    import httpx2
    import openai

    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append((bool(body.get("background")), request.extensions.get("timeout")))
        if body.get("background"):
            return httpx2.Response(400, json={"error": {"message": "Background mode is not supported for this "
                                                                   "organization", "type": "invalid_request_error"}})
        raise httpx2.ReadTimeout("timed out", request=request)

    sdk = openai.OpenAI(api_key="sk", http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
                        max_retries=3)  # like the cached client's SDK
    r = _researcher(monkeypatch, sdk)
    with pytest.raises(openai.APITimeoutError):
        r.run("q")
    foreground = [t for background, t in calls if not background]
    assert len(foreground) == 1
    assert foreground[0]["read"] == 45 * 60


def test_research_openai_report_leaves_out_commentary(monkeypatch):
    import openai

    done = _responses_body("REPORT")
    done["output"][0]["phase"] = "final_answer"
    done["output"].insert(0, dict(done["output"][0], id="m0", phase="commentary",
                                  content=[{"type": "output_text", "text": "Searching... ", "annotations": []}]))
    rec = Recorder((200, done))
    sdk = openai.OpenAI(api_key="sk", http_client=openai.DefaultHttpxClient(transport=rec.transport()), max_retries=0)
    r = _researcher(monkeypatch, sdk)
    assert r.run("q") == "REPORT"


def _anthropic_researcher(monkeypatch, replies):
    from cellvoyager.deepresearch import DeepResearcher

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    r = DeepResearcher(model="anthropic/claude-sonnet-5-5")
    seen = []

    class Stream:
        def __init__(self, **kw):
            seen.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return replies.pop(0)

    r._sdk = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream(**kw)))
    return r, seen


def _segment(stop, *texts):
    blocks = [SimpleNamespace(type="server_tool_use")] + [SimpleNamespace(type="text", text=t) for t in texts]
    return SimpleNamespace(stop_reason=stop, content=blocks)


def test_research_anthropic_keeps_text_from_every_segment(monkeypatch):
    r, seen = _anthropic_researcher(monkeypatch, [
        _segment("pause_turn", "Part one. "), _segment("pause_turn", "Part two. "), _segment("end_turn", "Part three."),
    ])
    assert r.run("q") == "Part one. Part two. Part three."
    # Each continuation sends the paused content back as one assistant turn.
    assert [m["role"] for m in seen[2]["messages"]] == ["user", "assistant"]
    assert len(seen[2]["messages"][1]["content"]) == 4


def test_research_anthropic_runs_out_of_continuations(monkeypatch, caplog):
    from cellvoyager import deepresearch

    monkeypatch.setattr(deepresearch, "_MAX_CONTINUATIONS", 1)
    r, _ = _anthropic_researcher(monkeypatch, [_segment("pause_turn", "Some "), _segment("pause_turn", "findings")])
    with caplog.at_level(logging.WARNING, logger="cellvoyager.deepresearch"):
        assert r.run("q") == "Some findings"
    assert "did not finish" in caplog.text

    r, _ = _anthropic_researcher(monkeypatch, [_segment("pause_turn"), _segment("pause_turn")])
    with pytest.raises(LLMError, match="did not finish"):
        r.run("q")
