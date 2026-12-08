"""Background research step ("DeepResearch").

Before idea generation, a model with a built-in web search tool reads current literature
and writes a short background report plus candidate analyses.

- OpenAI: Responses API with the `web_search` tool, run in background mode and polled.
  (OpenAI retired the dedicated o3/o4-mini deep-research models on 2026-07-23; their
  docs now recommend a reasoning model with web search for multi-step research.)
- Anthropic: Messages API with the server-side web search tool.

Bedrock, Ollama and other compatible servers have no built-in web search, so this step
needs an OpenAI or Anthropic API model (`--research-model`).
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Optional

from cellvoyager.llm import LLMConfigError, LLMError, LLMRefusal, get_client, parse_model_spec
from cellvoyager.llm.openai_client import responses_text
from cellvoyager.llm.spec import DEFAULT_OPENAI_RESEARCH_MODEL

log = logging.getLogger(__name__)

_POLL_SECONDS = 5
_MAX_WAIT_SECONDS = 45 * 60
_MAX_CONTINUATIONS = 10  # Anthropic: how many paused (pause_turn) turns to resume
_DYNAMIC_WEB_SEARCH = re.compile(r"claude-(fable|mythos|opus-5|opus-4-[6-9]|sonnet-5|sonnet-4-[6-9])")


def _openai_reasoning_model(model: str) -> bool:
    return model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")) and "chat" not in model


class DeepResearcher:
    def __init__(self, openai_api_key: str | None = None, model=None, base_url: str | None = None):
        """
        Args:
            openai_api_key: Optional explicit OpenAI key (kept for older callers).
            model: Model spec with web search support, e.g. "openai/gpt-6.2-astra" or
                "anthropic/claude-sonnet-5-5". Defaults to $DEEP_RESEARCH_MODEL, then
                DEFAULT_OPENAI_RESEARCH_MODEL.
            base_url: Optional endpoint override for the chosen provider.
        """
        model = model or os.environ.get("DEEP_RESEARCH_MODEL") or DEFAULT_OPENAI_RESEARCH_MODEL
        self.spec = parse_model_spec(model, base_url)
        if not self.spec.supports_web_search:
            raise LLMConfigError(
                f"{self.spec.id} can't run the research step: it needs the OpenAI or Anthropic API, "
                "which provide a built-in web search tool. Pass --research-model, e.g. "
                "anthropic/claude-sonnet-5-5 or openai/gpt-6.2-astra."
            )
        if openai_api_key and self.spec.provider == "openai":
            import openai

            self._sdk = openai.OpenAI(api_key=openai_api_key, base_url=self.spec.resolved_base_url())
        else:
            self._sdk = get_client(self.spec).client

    @property
    def model(self) -> str:
        return self.spec.model

    def research_from_paper_summary(
        self, paper_summary: str, adata_summary: Optional[str], available_packages: str
    ) -> str:
        """Run the research step on the dataset/paper context and return the report text."""
        template = open(os.path.join(os.path.dirname(__file__), "prompts", "deepresearch.txt")).read()
        prompt = template.format(
            paper_summary=paper_summary, adata_summary=adata_summary, available_packages=available_packages
        )
        return self.run(prompt)

    def run(self, prompt: str) -> str:
        if self.spec.provider == "openai":
            return self._run_openai(prompt)
        return self._run_anthropic(prompt)

    # ----- OpenAI ------------------------------------------------------------------------

    def _run_openai(self, prompt: str) -> str:
        import openai

        kw = {
            "model": self.model,
            "input": prompt,
            "tools": [{"type": "web_search"}],
            "max_output_tokens": 64_000,
        }
        if _openai_reasoning_model(self.model):
            kw["reasoning"] = {"effort": os.environ.get("CELLVOYAGER_RESEARCH_EFFORT", "high")}
        try:
            resp = self._sdk.responses.create(background=True, **kw)
        except openai.BadRequestError as e:
            if "background" not in str(e).lower():
                raise
            # Some organizations (e.g. zero data retention) can't use background mode. No SDK
            # retries here: a timed-out request would re-run the whole research step.
            resp = self._sdk.with_options(timeout=_MAX_WAIT_SECONDS, max_retries=0).responses.create(**kw)
        deadline = time.monotonic() + _MAX_WAIT_SECONDS
        try:
            while getattr(resp, "status", None) in ("queued", "in_progress"):
                if time.monotonic() > deadline:
                    raise LLMError(f"research step timed out after {_MAX_WAIT_SECONDS // 60} minutes")
                time.sleep(_POLL_SECONDS)
                resp = self._sdk.responses.retrieve(resp.id)
        except BaseException:
            # Timeout, a polling error or Ctrl-C: don't leave the background job running (and billing).
            self._cancel(resp)
            raise
        text = responses_text(resp)  # final answer only, not the "commentary" between searches
        if resp.status != "completed":
            detail = getattr(resp, "error", None) or getattr(resp, "incomplete_details", None)
            if text.strip() and resp.status == "incomplete":
                log.warning("research step ended early (%s); using the partial report", detail)
                return text
            raise LLMError(f"research step ended with status {resp.status}: {detail}")
        return text

    def _cancel(self, resp) -> None:
        if getattr(resp, "status", None) not in ("queued", "in_progress") or not getattr(resp, "id", None):
            return
        try:
            self._sdk.responses.cancel(resp.id)
        except Exception as e:  # best effort; the original error matters more
            log.warning("could not cancel background research response %s: %s", resp.id, e)

    # ----- Anthropic -------------------------------------------------------------------------

    def _run_anthropic(self, prompt: str) -> str:
        tool_type = "web_search_20260209" if _DYNAMIC_WEB_SEARCH.search(self.model) else "web_search_20250305"
        tools = [{"type": tool_type, "name": "web_search", "max_uses": 20}]
        messages: list = [{"role": "user", "content": prompt}]
        texts: list[str] = []
        resp = None
        for _ in range(_MAX_CONTINUATIONS + 1):
            with self._sdk.messages.stream(
                model=self.model, max_tokens=32_000, messages=messages, tools=tools
            ) as stream:
                resp = stream.get_final_message()
            if resp.stop_reason == "refusal":
                raise LLMRefusal(f"{self.spec.id} declined the research request")
            # A paused turn's text is part of the answer: keep every segment's text.
            texts.extend(b.text for b in resp.content if getattr(b, "type", None) == "text")
            if resp.stop_reason != "pause_turn":
                break
            # Resume the paused turn: send its content back as (the end of) the assistant turn.
            if messages[-1]["role"] == "assistant":
                messages = messages[:-1] + [
                    {"role": "assistant", "content": list(messages[-1]["content"]) + list(resp.content)}
                ]
            else:
                messages = messages + [{"role": "assistant", "content": list(resp.content)}]
        report = "".join(texts).strip()
        stop = getattr(resp, "stop_reason", None)
        if stop in ("pause_turn", "max_tokens", "model_context_window_exceeded"):
            if not report:
                raise LLMError(f"research step did not finish (stop_reason={stop}) and wrote no report")
            log.warning("research step did not finish (stop_reason=%s); using the partial report", stop)
        return report
