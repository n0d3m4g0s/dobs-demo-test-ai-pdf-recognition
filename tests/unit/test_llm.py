from pathlib import Path

import pytest
from pydantic import BaseModel

from bse.llm import (
    LLMClient,
    ZaiAsyncWrapper,
    ocr_page_via_api,
    render_page_png,
    structured_complete,
)


def test_llm_client_reads_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key-123")
    monkeypatch.setenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4")
    c = LLMClient.from_env()
    assert c.text_model == "glm-4.7-flashx"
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


# -- Fakes for async_completions polling + sync completions ----------------


class _FakeUsage:
    prompt_tokens = 10
    completion_tokens = 5


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str):
        self.message = _FakeMessage(content)


class _FakeAsyncTask:
    def __init__(self, task_id: str = "task-1"):
        self.id = task_id
        self.task_status = "PROCESSING"


class _FakeAsyncCompletion:
    def __init__(self, content: str, status: str = "SUCCESS"):
        self.task_status = status
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeAsyncCompletionsAPI:
    """In-memory fake of client.chat.async_completions."""

    def __init__(self, contents: list[str], statuses: list[str] | None = None):
        # contents[i] is the response for the i-th task that reaches SUCCESS.
        self._contents = list(contents)
        # poll script: how many PROCESSING ticks before SUCCESS for each task
        self._poll_script = statuses or ["PROCESSING", "SUCCESS"]
        self._poll_idx = 0
        self.create_calls: list[dict] = []
        self._task_seq = 0

    def create(self, **kw):
        self.create_calls.append(kw)
        self._task_seq += 1
        self._poll_idx = 0
        return _FakeAsyncTask(task_id=f"task-{self._task_seq}")

    def retrieve_completion_result(self, task_id: str):
        status = self._poll_script[min(self._poll_idx, len(self._poll_script) - 1)]
        self._poll_idx += 1
        if status == "SUCCESS":
            # Pop the content for this task index.
            content = self._contents.pop(0) if self._contents else "{}"
            return _FakeAsyncCompletion(content=content, status="SUCCESS")
        return _FakeAsyncTask(task_id=task_id)


class _FakeChat:
    def __init__(self, async_api):
        self.asyncCompletions = async_api


class _FakeZai:
    def __init__(self, async_api):
        self.chat = _FakeChat(async_api)


def _make_wrapper(contents: list[str], statuses=None) -> tuple[ZaiAsyncWrapper, _FakeAsyncCompletionsAPI]:
    api = _FakeAsyncCompletionsAPI(contents=contents, statuses=statuses)
    fake_zai = _FakeZai(api)
    # Skip sleeps in tests.
    wrapper = ZaiAsyncWrapper(
        client=fake_zai,  # type: ignore[arg-type]
        poll_initial_s=0.0, poll_cap_s=0.0, poll_multiplier=1.0,
    )
    return wrapper, api


@pytest.mark.asyncio
async def test_structured_complete_returns_model_and_usage(monkeypatch):
    wrapper, _api = _make_wrapper(contents=['{"value": 42}'])
    # Speed up: noop asyncio.sleep used inside the polling loop.
    async def _noop(*a, **kw):
        return None
    monkeypatch.setattr("bse.llm.asyncio.sleep", _noop)

    result, usage = await structured_complete(
        wrapper, response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
        model="glm-4.6",
    )
    assert result.value == 42
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5


@pytest.mark.asyncio
async def test_structured_complete_retries_on_validation_error(monkeypatch):
    wrapper, _api = _make_wrapper(
        contents=['{"value": "not-an-int"}', '{"value": 7}'],
    )
    async def _noop(*a, **kw):
        return None
    monkeypatch.setattr("bse.llm.asyncio.sleep", _noop)

    result, usage = await structured_complete(
        wrapper, response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
        model="glm-4.6", max_retries=1,
    )
    assert result.value == 7
    # Usage accumulates across both attempts.
    assert usage.input_tokens == 20
    assert usage.output_tokens == 10


@pytest.mark.asyncio
async def test_structured_complete_retries_on_rate_limit(monkeypatch):
    import httpx
    from zai.core._errors import APIReachLimitError

    # First create() raises rate-limit, second create() succeeds.
    raise_count = {"n": 0}
    real_api = _FakeAsyncCompletionsAPI(contents=['{"value": 1}'])
    original_create = real_api.create

    def maybe_raise_create(**kw):
        if raise_count["n"] == 0:
            raise_count["n"] += 1
            request = httpx.Request("POST", "https://example.com")
            response = httpx.Response(429, request=request)
            raise APIReachLimitError("rate limited", response=response)
        return original_create(**kw)

    real_api.create = maybe_raise_create  # type: ignore[method-assign]
    fake_zai = _FakeZai(real_api)
    wrapper = ZaiAsyncWrapper(
        client=fake_zai,  # type: ignore[arg-type]
        poll_initial_s=0.0, poll_cap_s=0.0, poll_multiplier=1.0,
    )

    async def _noop(*a, **kw):
        return None
    monkeypatch.setattr("bse.llm.asyncio.sleep", _noop)

    result, _usage = await structured_complete(
        wrapper, response_model=_Demo,
        messages=[{"role": "user", "content": "hi"}],
        model="glm-4.6",
    )
    assert result.value == 1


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


def test_window_timeout_default(monkeypatch):
    """Default of BSE_WINDOW_TIMEOUT_S is 300s."""
    import importlib
    monkeypatch.delenv("BSE_WINDOW_TIMEOUT_S", raising=False)
    import bse.llm
    importlib.reload(bse.llm)
    assert bse.llm.WINDOW_TIMEOUT_S == 300.0


def test_window_timeout_override(monkeypatch):
    """BSE_WINDOW_TIMEOUT_S env var overrides default."""
    import importlib
    monkeypatch.setenv("BSE_WINDOW_TIMEOUT_S", "30")
    import bse.llm
    importlib.reload(bse.llm)
    assert bse.llm.WINDOW_TIMEOUT_S == 30.0


@pytest.mark.asyncio
async def test_structured_complete_retries_on_5xx_then_succeeds(monkeypatch):
    """5xx errors should retry up to BSE_ZAI_5XX_RETRIES times with exp backoff."""
    from zai.core._errors import APIInternalError
    import httpx
    from bse.llm import structured_complete, ZaiAsyncWrapper

    class _Resp(BaseModel):
        x: int

    # Build a mock wrapper.complete that fails twice then succeeds.
    call_count = {"n": 0}

    async def fake_complete(**kwargs):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            req = httpx.Request("POST", "https://api.z.ai/test")
            raise APIInternalError(
                "Error code: 500", response=httpx.Response(500, request=req),
            )
        # Third call succeeds
        from types import SimpleNamespace
        msg = SimpleNamespace(content='{"x": 42}')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[choice], usage=usage)

    wrapper = ZaiAsyncWrapper(client=None)  # client unused; wrapper.complete is patched
    monkeypatch.setattr(wrapper, "complete", fake_complete)

    # Make sleep no-op so the test runs fast
    async def fake_sleep(_s): pass
    monkeypatch.setattr("bse.llm.asyncio.sleep", fake_sleep)

    obj, usage = await structured_complete(
        wrapper, response_model=_Resp,
        messages=[{"role": "user", "content": "test"}],
        model="glm-4.6",
    )
    assert obj.x == 42
    assert call_count["n"] == 3  # 2 failures + 1 success


@pytest.mark.asyncio
async def test_structured_complete_5xx_exhausts_after_5_retries(monkeypatch):
    """After _ZAI_5XX_RETRIES + 1 attempts, propagate the last error."""
    from zai.core._errors import APIInternalError
    import httpx
    from bse.llm import structured_complete, ZaiAsyncWrapper

    class _Resp(BaseModel):
        x: int

    call_count = {"n": 0}

    async def always_fails(**kwargs):
        call_count["n"] += 1
        req = httpx.Request("POST", "https://api.z.ai/test")
        raise APIInternalError(
            "Error code: 500", response=httpx.Response(500, request=req),
        )

    wrapper = ZaiAsyncWrapper(client=None)
    monkeypatch.setattr(wrapper, "complete", always_fails)

    async def fake_sleep(_s): pass
    monkeypatch.setattr("bse.llm.asyncio.sleep", fake_sleep)

    with pytest.raises(APIInternalError):
        await structured_complete(
            wrapper, response_model=_Resp,
            messages=[{"role": "user", "content": "test"}],
            model="glm-4.6",
        )
    # 5 retries means 1 initial + 5 retries = 6 total attempts
    assert call_count["n"] == 6


@pytest.mark.asyncio
async def test_structured_vision_complete_uses_sync_endpoint_no_response_format(monkeypatch):
    """vision_repair должен идти через sync chat.completions.create (не async),
    потому что Z.ai vision не поддерживается на /async/chat/completions
    (возвращает 500). Также: response_format не передаётся вообще, _strip_fences
    извлекает JSON из обёрнутого ответа (special tokens, prose, fences).
    """
    from bse.llm import structured_vision_complete
    from types import SimpleNamespace

    class _Resp(BaseModel):
        x: int

    captured_call_args = {}

    def fake_sync_create(**kwargs):
        captured_call_args.update(kwargs)
        msg = SimpleNamespace(content='<|begin_of_box|>{"x": 11}<|end_of_box|>')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=20, completion_tokens=8)
        return SimpleNamespace(choices=[choice], usage=usage)

    fake_chat = SimpleNamespace(completions=SimpleNamespace(create=fake_sync_create))
    fake_client = SimpleNamespace(chat=fake_chat)

    obj, usage = await structured_vision_complete(
        fake_client, response_model=_Resp,
        messages=[{"role": "user", "content": [{"type": "text", "text": "x"}]}],
        model="glm-4.6v-flashx",
    )
    assert obj.x == 11
    # response_format MUST NOT be in the sync call args (or must be None)
    assert "response_format" not in captured_call_args or captured_call_args.get("response_format") is None
    assert captured_call_args.get("model") == "glm-4.6v-flashx"
    assert usage.input_tokens == 20
    assert usage.output_tokens == 8


@pytest.mark.asyncio
async def test_structured_vision_complete_retries_on_5xx(monkeypatch):
    """5xx ретраи работают и в vision path."""
    from bse.llm import structured_vision_complete
    from zai.core._errors import APIInternalError
    from types import SimpleNamespace
    import httpx

    class _Resp(BaseModel):
        x: int

    call_count = {"n": 0}

    def fake_sync_create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            req = httpx.Request("POST", "https://api.z.ai/test")
            raise APIInternalError(
                "Error code: 500", response=httpx.Response(500, request=req),
            )
        msg = SimpleNamespace(content='{"x": 42}')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[choice], usage=usage)

    fake_chat = SimpleNamespace(completions=SimpleNamespace(create=fake_sync_create))
    fake_client = SimpleNamespace(chat=fake_chat)

    async def fake_sleep(_s): pass
    monkeypatch.setattr("bse.llm.asyncio.sleep", fake_sleep)

    obj, _ = await structured_vision_complete(
        fake_client, response_model=_Resp,
        messages=[{"role": "user", "content": "x"}],
        model="glm-4.6v-flashx",
    )
    assert obj.x == 42
    assert call_count["n"] == 3


def test_strip_fences_handles_json_array_response():
    """Vision models sometimes return bare arrays in markdown fences:
    `\\`\\`\\`json\\n[...]\\n\\`\\`\\``. _strip_fences must return the array,
    not strip everything looking for {.
    """
    from bse.llm import _strip_fences

    # bare array in fences
    assert _strip_fences('```json\n[1, 2, 3]\n```') == '[1, 2, 3]'
    # array with prose before
    assert _strip_fences('Here are the rows:\n[{"x": 1}, {"x": 2}]') == '[{"x": 1}, {"x": 2}]'
    # array with special tokens
    assert _strip_fences('<|begin_of_box|>[]<|end_of_box|>') == '[]'


def test_coerce_array_to_schema_wraps_when_schema_has_single_list_field():
    """When schema is {"transactions": [...]} and content is a bare [...],
    the array is wrapped to match the schema."""
    from bse.llm import _coerce_array_to_schema

    class _One(BaseModel):
        transactions: list[int]

    # array gets wrapped
    out = _coerce_array_to_schema('[1, 2, 3]', _One)
    assert out == '{"transactions": [1, 2, 3]}'

    # object passes through untouched
    out = _coerce_array_to_schema('{"transactions": [1]}', _One)
    assert out == '{"transactions": [1]}'

    class _Multi(BaseModel):
        a: list[int]
        b: int

    # multi-field schema: don't wrap
    out = _coerce_array_to_schema('[1, 2]', _Multi)
    assert out == '[1, 2]'

    class _NonList(BaseModel):
        name: str

    # not a list field: don't wrap
    out = _coerce_array_to_schema('[1, 2]', _NonList)
    assert out == '[1, 2]'


def test_strip_fences_handles_glm_special_tokens():
    """GLM-4.5V / 4.6V иногда оборачивают output в <|begin_of_box|>...<|end_of_box|>
    несмотря на инструкцию вернуть голый JSON. Также бывает prose до/после.
    _strip_fences должен извлекать JSON object из любого этого.
    """
    from bse.llm import _strip_fences

    # Plain JSON: passes through
    assert _strip_fences('{"x": 42}') == '{"x": 42}'
    # Markdown fence (existing behavior)
    assert _strip_fences('```json\n{"x": 42}\n```') == '{"x": 42}'
    # GLM special tokens
    assert _strip_fences('<|begin_of_box|>{"x": 42}<|end_of_box|>') == '{"x": 42}'
    # Special tokens with whitespace
    assert _strip_fences('<|begin_of_box|>\n{"x": 42}\n<|end_of_box|>') == '{"x": 42}'
    # Prose before/after JSON
    assert _strip_fences('Here is the result:\n{"x": 42}\n\nDone.') == '{"x": 42}'
    # Combined: tokens + prose
    s = 'thinking...\n<|begin_of_box|>\n{"x": 42, "y": [1, 2]}\n<|end_of_box|>'
    assert _strip_fences(s) == '{"x": 42, "y": [1, 2]}'


@pytest.mark.asyncio
async def test_structured_complete_omits_response_format_for_vision(monkeypatch):
    """Z.ai vision endpoints (glm-4.6v/4.6v-flashx/4.6v-flash/4.5v/5v-turbo)
    возвращают 500 если передать response_format. Параметр документирован
    только для text моделей. structured_complete должен detect vision-модель
    по имени и не передавать response_format в wrapper.complete.
    """
    from bse.llm import structured_complete, ZaiAsyncWrapper
    from types import SimpleNamespace

    class _Resp(BaseModel):
        x: int

    captured = {}

    async def fake_complete(**kwargs):
        captured.update(kwargs)
        msg = SimpleNamespace(content='{"x": 7}')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[choice], usage=usage)

    wrapper = ZaiAsyncWrapper(client=None)
    monkeypatch.setattr(wrapper, "complete", fake_complete)

    # Vision call: response_format should be None
    obj, _ = await structured_complete(
        wrapper, response_model=_Resp,
        messages=[{"role": "user", "content": "x"}],
        model="glm-4.6v-flashx",
    )
    assert obj.x == 7
    assert captured.get("response_format") is None, (
        f"vision call must not pass response_format, got {captured.get('response_format')}"
    )

    # Text call: response_format stays {"type": "json_object"}
    captured.clear()
    obj, _ = await structured_complete(
        wrapper, response_model=_Resp,
        messages=[{"role": "user", "content": "x"}],
        model="glm-4.6",
    )
    assert obj.x == 7
    assert captured.get("response_format") == {"type": "json_object"}
