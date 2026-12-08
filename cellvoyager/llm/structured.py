"""Helpers for JSON-schema structured output.

Providers that support native structured output use it directly. This module holds
the shared pieces: a strict JSON schema for providers that take a raw schema, and a
prompt-based fallback (schema in the prompt, parse, validate, retry with the error)
for endpoints that reject native structured output, such as some local servers.
"""
from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ValidationError

from cellvoyager.llm.errors import StructuredOutputError

if TYPE_CHECKING:  # pragma: no cover
    from cellvoyager.llm.base import LLMClient

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


# JSON Schema keywords whose value is a map of subschemas, a list of subschemas, or one subschema.
# Everything else in a schema node is a plain keyword, so a property *named* "title" or
# "default" is never mistaken for one.
_SUBSCHEMA_MAPS = ("properties", "$defs", "definitions", "patternProperties", "dependentSchemas")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SUBSCHEMA_VALUES = ("items", "additionalProperties", "not", "contains", "if", "then", "else")

# Validation keywords that structured-output APIs reject (Anthropic, Bedrock, OpenAI strict mode).
# With api=True they move into the description, as the provider SDKs do, so the model still sees them.
_API_UNSUPPORTED = (
    "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "maxItems", "uniqueItems", "minProperties", "maxProperties",
)


def strict_json_schema(schema: type[BaseModel], *, api: bool = False) -> dict:
    """A JSON schema where every object lists all properties as required and
    sets additionalProperties: false, with defaults and titles removed.
    This is the subset accepted by OpenAI strict mode, Anthropic and Bedrock.

    api=True also moves validation keywords those APIs reject (minLength, maximum, ...)
    into the description."""
    raw = copy.deepcopy(schema.model_json_schema())

    def walk(node):
        if not isinstance(node, dict):
            return
        node.pop("default", None)
        node.pop("title", None)
        if api:
            moved = {k: node.pop(k) for k in _API_UNSUPPORTED if k in node}
            if isinstance(node.get("minItems"), int) and node["minItems"] > 1:
                moved["minItems"] = node.pop("minItems")
            if moved:
                note = "{" + ", ".join(f"{k}: {v}" for k, v in moved.items()) + "}"
                node["description"] = (node["description"] + "\n\n" if node.get("description") else "") + note
        for key in _SUBSCHEMA_MAPS:
            if isinstance(node.get(key), dict):
                for sub in node[key].values():
                    walk(sub)
        for key in _SUBSCHEMA_LISTS:
            if isinstance(node.get(key), list):
                for sub in node[key]:
                    walk(sub)
        for key in _SUBSCHEMA_VALUES:
            walk(node.get(key))
        if node.get("type") == "object" or "properties" in node:
            node["required"] = list(node.get("properties", {}).keys())
            node["additionalProperties"] = False

    walk(raw)
    return raw


def schema_name(schema: type[BaseModel]) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", schema.__name__)[:64] or "response"


def extract_json(text: str) -> object:
    """Parse the JSON object in a model reply, tolerating code fences and surrounding prose."""
    if text is None:
        raise ValueError("empty response")
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the response")
    return json.loads(s[start : end + 1])


def parse_into(schema: type[T], text: str) -> T:
    return schema.model_validate(extract_json(text))


def schema_instructions(schema: type[BaseModel]) -> str:
    return (
        "Respond with only a single JSON object that conforms to this JSON Schema. "
        "Do not wrap it in markdown code fences and do not add any text before or after it.\n\n"
        + json.dumps(strict_json_schema(schema), indent=2)
    )


def complete_via_prompt(
    client: "LLMClient",
    messages: list[dict],
    schema: type[T],
    system: str | None,
    max_tokens: int | None,
    retries: int = 2,
) -> T:
    """Ask for JSON in the prompt, validate it, and retry with the validation error."""
    sys_prompt = (system + "\n\n" if system else "") + schema_instructions(schema)
    convo = list(messages)
    last_error: Exception | None = None
    for _ in range(retries + 1):
        text = client._complete_text(sys_prompt, convo, max_tokens)
        try:
            return parse_into(schema, text)
        except (ValueError, ValidationError) as e:
            last_error = e
            if text and text.strip():
                convo = convo + [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            f"That reply was not valid against the schema: {e}\n"
                            "Reply again with only the corrected JSON object."
                        ),
                    },
                ]
            else:
                # No text to show the model. An empty assistant turn is rejected by some APIs,
                # so add the reminder to the last user turn instead.
                convo = _with_note(convo, _EMPTY_REPLY_NOTE)
    raise StructuredOutputError(
        f"{client.spec.id} did not return valid {schema.__name__} JSON after {retries + 1} attempts: {last_error}"
    )


_EMPTY_REPLY_NOTE = "(Your previous reply was empty. Reply with only the JSON object described above.)"


def _with_note(messages: list[dict], note: str) -> list[dict]:
    """messages with `note` added to the last user turn (or as a new user turn)."""
    if not messages or messages[-1].get("role") != "user":
        return messages + [{"role": "user", "content": note}]
    last = dict(messages[-1])
    content = last.get("content")
    if isinstance(content, str):
        if content.endswith(note):
            return messages
        last["content"] = (content + "\n\n" if content else "") + note
    else:
        parts = list(content or [])
        if parts and parts[-1].get("type") == "text" and parts[-1].get("text") == note:
            return messages
        last["content"] = parts + [{"type": "text", "text": note}]
    return messages[:-1] + [last]
