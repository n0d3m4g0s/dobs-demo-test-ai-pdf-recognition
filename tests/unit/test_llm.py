from bse.llm import LLMClient


def test_llm_client_reads_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key-123")
    monkeypatch.setenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    c = LLMClient.from_env()
    assert c.text_model == "glm-4.6"
    assert c.api_key == "test-key-123"


def test_llm_client_raises_when_no_key(monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    import pytest
    with pytest.raises(RuntimeError, match="ZAI_API_KEY"):
        LLMClient.from_env()


import pytest
from pydantic import BaseModel

from bse.llm import LLMClient, chat_structured


class _Demo(BaseModel):
    value: int


class _FakeChoice:
    def __init__(self, msg): self.message = msg


class _FakeUsage:
    prompt_tokens = 10
    completion_tokens = 5


class _FakeResp:
    usage = _FakeUsage()
    choices = [_FakeChoice(type("M", (), {"content": '{"value": 42}'})())]


class _FakeInstructor:
    async def create_with_completion(self, **kw):
        return _Demo(value=42), _FakeResp()


@pytest.mark.asyncio
async def test_chat_structured_returns_model_and_usage():
    client = LLMClient(api_key="x", base_url="x")
    client._instructor = _FakeInstructor()  # type: ignore[attr-defined]
    result, usage = await chat_structured(
        client,
        response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.value == 42
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5
