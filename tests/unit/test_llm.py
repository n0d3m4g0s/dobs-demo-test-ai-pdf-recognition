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
