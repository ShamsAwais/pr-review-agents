import pytest

from pr_review_agents import cli


@pytest.mark.parametrize(
    ("model", "rpm"),
    [
        ("gemini-3.8-flash", 4),
        ("models/gemini-3.1-flash-lite", 12),
        ("Gemini-3.5-Flash-Lite-preview", 12),
        ("gemma-4-31b-it", 25),
        ("gpt-4o-mini", 0),
    ],
)
def test_default_rpm_per_model(model, rpm):
    assert cli.default_rpm(model) == rpm


def test_make_llm_routes_google_models_and_honours_overrides(monkeypatch):
    for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "LLM_RPM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")

    monkeypatch.setenv("LLM_MODEL", "models/gemini-3.1-flash-lite")
    llm, model = cli.make_llm()
    assert model == "models/gemini-3.1-flash-lite"
    assert str(llm.inner._client.base_url) == cli.GEMINI_BASE_URL
    assert llm.inner._client.api_key == "g-key" and llm.inner._client.max_retries == 0
    assert llm.min_interval == pytest.approx(60 / 12)

    monkeypatch.setenv("LLM_RPM", "0")
    assert cli.make_llm()[0].min_interval == 0

    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("LLM_RPM")
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")
    llm, _ = cli.make_llm()
    assert llm.inner._client.api_key == "o-key" and llm.min_interval == 0
