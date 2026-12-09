import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_PROVIDER_ENV = [
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
    "MOONSHOT_API_KEY", "MOONSHOT_BASE_URL", "OLLAMA_HOST", "OLLAMA_API_KEY", "OPENAI_COMPATIBLE_BASE_URL",
    "OPENAI_COMPATIBLE_API_KEY", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "DEEP_RESEARCH_MODEL",
    "CELLVOYAGER_MAX_OUTPUT_TOKENS", "CELLVOYAGER_MODEL", "CELLVOYAGER_EXECUTION_MODEL", "CELLVOYAGER_REASONING_EFFORT", "CELLVOYAGER_OPENAI_API",
    "CELLVOYAGER_ANTHROPIC_FALLBACKS", "CELLVOYAGER_LLM_TIMEOUT", "CELLVOYAGER_RESEARCH_EFFORT",
    "ANTHROPIC_CONFIG_DIR", "ANTHROPIC_BEDROCK_BASE_URL", "ANTHROPIC_BEDROCK_MANTLE_BASE_URL",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Isolate tests from the developer's real credentials and endpoints."""
    import os

    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    for name in [k for k in os.environ if k.startswith("CLAUDE_CODE_USE_")]:  # Claude Code provider switches
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.aws, no ~/.config/anthropic
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws_config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws_credentials"))
    from cellvoyager.llm import clear_client_cache

    clear_client_cache()
    yield
    clear_client_cache()


class Recorder:
    """httpx2 mock transport that records requests and replies from a list of handlers."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        import httpx2

        self.requests.append(request)
        status, body = self.responses.pop(0)
        if status == 200 and isinstance(body, dict) and body.get("type") == "message" and self._wants_stream(request):
            # The Anthropic client streams; replay the canned Message as Messages API SSE events.
            return httpx2.Response(status, text=anthropic_sse(body), headers={"content-type": "text/event-stream"})
        if isinstance(body, (dict, list)):
            return httpx2.Response(status, json=body)
        return httpx2.Response(status, text=body, headers={"content-type": "text/event-stream"})

    @staticmethod
    def _wants_stream(request) -> bool:
        try:
            return bool(json.loads(request.content).get("stream"))
        except Exception:
            return False

    def body(self, i=-1):
        return json.loads(self.requests[i].content)

    def transport(self):
        import httpx2

        return httpx2.MockTransport(self)


def anthropic_sse(message: dict) -> str:
    """A complete Messages API event stream for a canned (non-streaming) Message dict."""
    events = []

    def emit(kind, data):
        events.append(f"event: {kind}\ndata: {json.dumps(data)}\n\n")

    start = {**message, "content": [], "stop_reason": None, "stop_sequence": None}
    start.pop("stop_details", None)
    emit("message_start", {"type": "message_start", "message": start})
    for i, block in enumerate(message.get("content", [])):
        if block.get("type") == "text":
            emit("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            emit("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": block["text"]}})
        else:
            emit("content_block_start", {"type": "content_block_start", "index": i, "content_block": block})
        emit("content_block_stop", {"type": "content_block_stop", "index": i})
    delta = {"stop_reason": message.get("stop_reason"), "stop_sequence": message.get("stop_sequence")}
    if message.get("stop_details") is not None:
        delta["stop_details"] = message["stop_details"]
    emit("message_delta", {"type": "message_delta", "delta": delta, "usage": message.get("usage", {"output_tokens": 1})})
    emit("message_stop", {"type": "message_stop"})
    return "".join(events)


def converse_stream_events(resp: dict) -> dict:
    """What bedrock-runtime converse_stream returns for a canned converse() response."""
    events = [{"messageStart": {"role": "assistant"}}]
    for i, block in enumerate(resp.get("output", {}).get("message", {}).get("content", [])):
        if "text" in block:
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": block["text"]}}})
        elif "reasoningContent" in block:
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": {"reasoningContent": {"redactedContent": b"..."}}}})
        events.append({"contentBlockStop": {"contentBlockIndex": i}})
    events.append({"messageStop": {"stopReason": resp.get("stopReason", "end_turn")}})
    events.append({"metadata": {"usage": resp.get("usage", {}), "metrics": {"latencyMs": 1}}})
    return {"stream": events}


@pytest.fixture(autouse=True)
def converse_stream_via_converse(monkeypatch):
    """Bedrock clients stream (converse_stream). Tests stub or patch client.converse, so by default
    converse_stream replays converse()'s canned reply as stream events. Tests of the real
    ConverseStream request call use_real_converse_stream(llm)."""
    from cellvoyager.llm import bedrock_client

    original_init = bedrock_client.BedrockConverseClient.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        client = self.client
        client.converse_stream = lambda **kw: converse_stream_events(client.converse(**kw))

    monkeypatch.setattr(bedrock_client.BedrockConverseClient, "__init__", init)


def use_real_converse_stream(llm):
    """Undo converse_stream_via_converse for one client."""
    llm.client.__dict__.pop("converse_stream", None)
