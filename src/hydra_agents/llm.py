"""A small, typed LLM interface shared by all three projects.

Everything that talks to a model goes through :class:`LLM`. Production code uses
:class:`ClaudeLLM`; tests and offline demos use :class:`FakeLLM`, so every
pipeline is deterministic and runs in CI without an API key.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODEL = os.environ.get("PORTFOLIO_MODEL", "claude-opus-5-5")


class LLMError(RuntimeError):
    """The model call failed in a way the caller should treat as a failed step."""


class LLMRefusal(LLMError):
    """The model (and its fallback chain) declined the request."""


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds


class LLM(Protocol):
    usage: Usage

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        effort: Effort = "medium",
        max_tokens: int = 16000,
    ) -> T: ...

    def text(
        self,
        *,
        system: str,
        prompt: str,
        effort: Effort = "medium",
        max_tokens: int = 16000,
    ) -> str: ...


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema -> the strict shape structured outputs expects.

    Every object gets ``additionalProperties: false`` and all of its properties
    marked required. Defaults/titles are dropped because the API ignores them.
    """

    schema = copy.deepcopy(model.model_json_schema())

    def walk(node: Any, names: bool = False) -> None:
        # ``names`` is true for maps whose keys are field or model names
        # (``properties``, ``$defs``): a field called "title" must survive.
        if isinstance(node, dict):
            if not names:
                node.pop("title", None)
                node.pop("default", None)
                if node.get("type") == "object" and "properties" in node:
                    node["additionalProperties"] = False
                    node["required"] = list(node["properties"].keys())
            for key, value in node.items():
                walk(value, names=not names and key in ("properties", "$defs"))
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    return schema


class ClaudeLLM:
    """Claude via the official Anthropic SDK.

    * Structured output is enforced server-side (``output_config.format``), then
      validated again with Pydantic.
    * Server-side refusal fallbacks are on, so a safety-classifier false positive
      is retried on another model inside the same call instead of failing the run.
    * Credentials come from the environment (``ANTHROPIC_API_KEY`` or an
      ``ant auth login`` profile); nothing is hard-coded.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str = DEFAULT_MODEL, client: Any | None = None) -> None:
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()
        self.usage = Usage()
        self._lock = threading.Lock()

    def _call(
        self,
        *,
        system: str,
        prompt: str,
        effort: Effort,
        max_tokens: int,
        fmt: dict[str, Any] | None,
    ) -> str:
        import anthropic

        output_config: dict[str, Any] = {"effort": effort}
        if fmt is not None:
            output_config["format"] = fmt
        started = time.perf_counter()
        try:
            params: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
                "output_config": output_config,
                "betas": [self.FALLBACK_BETA],
                "fallbacks": "default",
            }
            response = self.client.beta.messages.create(**params)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"rate limited after SDK retries: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc

        with self._lock:
            self.usage.calls += 1
            self.usage.input_tokens += response.usage.input_tokens
            self.usage.output_tokens += response.usage.output_tokens
            self.usage.seconds += time.perf_counter() - started

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise LLMRefusal(f"model declined (category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("response hit max_tokens before finishing")
        texts = [b.text for b in response.content if b.type == "text"]
        if not texts:
            raise LLMError("model returned no text block")
        return "".join(texts)

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        effort: Effort = "medium",
        max_tokens: int = 16000,
    ) -> T:
        fmt = {"type": "json_schema", "schema": strict_json_schema(schema)}
        raw = self._call(
            system=system, prompt=prompt, effort=effort, max_tokens=max_tokens, fmt=fmt
        )
        try:
            return schema.model_validate_json(raw)
        except ValueError as exc:
            raise LLMError(f"structured output failed validation: {exc}") from exc

    def text(
        self, *, system: str, prompt: str, effort: Effort = "medium", max_tokens: int = 16000
    ) -> str:
        return self._call(
            system=system, prompt=prompt, effort=effort, max_tokens=max_tokens, fmt=None
        )


Handler = Callable[[str, str, type[BaseModel] | None], Any]


@dataclass
class FakeLLM:
    """Deterministic stand-in. ``handler(system, prompt, schema)`` returns a model
    instance, a dict (validated into ``schema``), a string (for ``text``), or
    raises to simulate an outage."""

    handler: Handler
    usage: Usage = field(default_factory=Usage)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def _record(self, system: str, prompt: str, schema: type[BaseModel] | None) -> Any:
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        self.usage.calls += 1
        return self.handler(system, prompt, schema)

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        effort: Effort = "medium",
        max_tokens: int = 16000,
    ) -> T:
        out = self._record(system, prompt, schema)
        if isinstance(out, schema):
            return out
        if isinstance(out, str):
            return schema.model_validate_json(out)
        return schema.model_validate(out)

    def text(
        self, *, system: str, prompt: str, effort: Effort = "medium", max_tokens: int = 16000
    ) -> str:
        out = self._record(system, prompt, None)
        return out if isinstance(out, str) else json.dumps(out)


def default_llm() -> LLM:
    return ClaudeLLM()
