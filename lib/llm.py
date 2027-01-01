"""The two models the personalization study calls, behind one small function each.

The writer (digests, Reflector, Curator) is Gemini through its OpenAI-compatible
endpoint; the simulated reader is an OpenAI model, so the model that rates a
card never comes from the family that wrote it. API keys are injected by the
network proxy or read from LLM_API_KEY / OPENAI_API_KEY.

Example:
    reply = complete(WRITER, [{"role": "user", "content": "Say ok"}])
    reply.text, reply.total_tokens
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import litellm


@dataclass(frozen=True)
class ModelConfig:
    model: str
    api_base: str | None
    api_key_variable: str


WRITER = ModelConfig(
    model=os.environ.get("MODEL") or "openai/gemini-3.5-flash",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key_variable="LLM_API_KEY",
)
READER = ModelConfig(
    model=os.environ.get("READER_MODEL") or "openai/gpt-5.5",
    api_base=None,
    api_key_variable="OPENAI_API_KEY",
)


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def json(self) -> dict:
        """The reply parsed as JSON, tolerating a ```json fence around it."""
        text = self.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        return json.loads(text)


def complete(config: ModelConfig, messages: list[dict], json_output: bool = False, **kwargs) -> Reply:
    response = litellm.completion(
        model=config.model,
        messages=messages,
        api_base=config.api_base,
        api_key=os.environ.get(config.api_key_variable) or "proxy-injected",
        num_retries=6,
        response_format={"type": "json_object"} if json_output else None,
        **kwargs,
    )
    return Reply(
        text=response.choices[0].message.content or "",
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
    )
