from pathlib import Path

import pytest
from pydantic import BaseModel

from bse.llm import (
    LLMClient,
    chat_structured,
    ocr_page_via_api,
    render_page_png,
)


def test_llm_client_reads_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key-123")
    monkeypatch.setenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    c = LLMClient.from_env()
    assert c.text_model == "glm-4.6"
    assert c.api_key == "test-key-123"


def test_llm_client_raises_when_no_key(monkeypatch):
    # Neutralize both process env and the .env fallback so from_env() truly
    # sees no key.
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setattr("bse.llm.load_dotenv", lambda *a, **kw: False)
    with pytest.raises(RuntimeError, match="ZAI_API_KEY"):
        LLMClient.from_env()


class _Demo(BaseModel):
    value: int


class _FakeUsage:
    prompt_tokens = 10
    completion_tokens = 5


class _FakeChoice:
    def __init__(self, msg):
        self.message = msg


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


def test_render_page_png_returns_png_bytes(text_pdf_path: Path):
    png = render_page_png(text_pdf_path, 1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.asyncio
async def test_ocr_page_via_api_parses_layout_response(
    text_pdf_path: Path, monkeypatch,
):
    """Mock the zai-sdk layout_parsing.create call and verify we map its
    LayoutDetail regions into our (text, list[WordBBox]) tuple."""
    from zai.types.ocr.layout_parsing_resp import (
        DataInfo,
        LayoutDetail,
        LayoutParsingResp,
        PageInfo,
    )

    fake_resp = LayoutParsingResp(
        id="x", created=0, model="glm-ocr",
        md_results="hello world",
        layout_details=[[
            LayoutDetail(index=0, label="text", bbox_2d=[10, 20, 50, 30], content="Hello"),
            LayoutDetail(index=1, label="text", bbox_2d=[60, 20, 100, 30], content="world"),
        ]],
        data_info=DataInfo(num_pages=1, pages=[PageInfo(width=600, height=800)]),
    )

    class _FakeLayoutParsing:
        def create(self, **kw):
            return fake_resp

    class _FakeZaiClient:
        def __init__(self, *a, **kw):
            self.layout_parsing = _FakeLayoutParsing()

    monkeypatch.setattr("bse.llm.ZaiClient", _FakeZaiClient)

    client = LLMClient(api_key="x", base_url="x")
    text, words = await ocr_page_via_api(client, text_pdf_path, 1)
    assert "Hello" in text and "world" in text
    assert len(words) == 2
    assert words[0].text == "Hello"
    assert words[0].page == 1
    assert words[0].x == 10.0
    assert words[0].w == 40.0  # 50 - 10
