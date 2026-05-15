from bse.llm import LLMClient


def test_llm_client_reads_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key-123")
    monkeypatch.setenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    c = LLMClient.from_env()
    assert c.text_model == "glm-4.6"
    assert c.api_key == "test-key-123"


def test_llm_client_raises_when_no_key(monkeypatch):
    # Neutralize both process env and the .env fallback so from_env() truly
    # sees no key. monkeypatch's setenv with empty string is treated as
    # "unset" by the empty-key branch in LLMClient.from_env().
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setattr("bse.llm.load_dotenv", lambda *a, **kw: False)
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
    client._instructor = _FakeInstructor()
    result, usage = await chat_structured(
        client,
        response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.value == 42
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5


import io
from pathlib import Path

from bse.llm import LLMClient, ocr_page_via_api, render_page_png


def test_render_page_png_returns_png_bytes(text_pdf_path: Path):
    png = render_page_png(text_pdf_path, 1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.asyncio
async def test_ocr_page_via_api_parses_response(text_pdf_path: Path, monkeypatch):
    client = LLMClient(api_key="x", base_url="x")

    class _R:
        usage = _FakeUsage()
        choices = [_FakeChoice(type("M", (), {
            "content": "<|begin_of_box|>(10,20,50,30)Hello<|end_of_box|> world"
        })())]

    class _RawClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    return _R()

    monkeypatch.setattr(client, "_raw", lambda: _RawClient())
    text, words = await ocr_page_via_api(client, text_pdf_path, 1)
    assert "Hello" in text
    assert any(w.text == "Hello" and w.x == 10.0 for w in words)
