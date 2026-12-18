from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from hydra_agents.llm import ClaudeLLM, LLMError, LLMRefusal, strict_json_schema


class Inner(BaseModel):
    x: int


class Outer(BaseModel):
    name: str
    items: list[Inner]
    note: str = "default"


def test_strict_schema_marks_everything_required():
    schema = strict_json_schema(Outer)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"name", "items", "note"}
    inner = schema["$defs"]["Inner"]
    assert inner["additionalProperties"] is False and inner["required"] == ["x"]
    assert "default" not in str(schema)


class Section(BaseModel):
    title: str
    default: str


class Doc(BaseModel):
    title: str
    sections: list[Section]


def test_strict_schema_keeps_fields_named_title_or_default():
    schema = strict_json_schema(Doc)
    assert set(schema["required"]) == {"title", "sections"}
    assert "title" in schema["properties"]
    section = schema["$defs"]["Section"]
    assert set(section["required"]) == {"title", "default"}
    assert "title" not in section["properties"]["title"]  # the keyword is still dropped
    Doc.model_validate({"title": "t", "sections": [{"title": "a", "default": "b"}]})


def _response(stop_reason="end_turn", text='{"x": 3}'):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber"),
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeClient:
    def __init__(self, response):
        self.kwargs = None
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return self._response


def test_claude_structured_sends_schema_effort_and_fallbacks():
    client = FakeClient(_response())
    llm = ClaudeLLM(client=client)
    assert llm.structured(system="s", prompt="p", schema=Inner, effort="high").x == 3
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"]["effort"] == "high"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default"
    assert "thinking" not in kw  # Opus 5.5 always thinks; effort is the control
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 10


def test_claude_refusal_and_truncation_raise():
    with pytest.raises(LLMRefusal):
        ClaudeLLM(client=FakeClient(_response("refusal"))).text(system="s", prompt="p")
    with pytest.raises(LLMError):
        ClaudeLLM(client=FakeClient(_response("max_tokens"))).text(system="s", prompt="p")
    with pytest.raises(LLMError):
        ClaudeLLM(client=FakeClient(_response(text="not json"))).structured(
            system="s", prompt="p", schema=Inner
        )
