import asyncio
import time

import httpx
import openai
import pytest
from fakes import SAMPLE_DIFF, RoutedLLM, text

from pr_review_agents import LLMUnavailableError, PullRequest, ResilientLLM, ReviewPipeline
from pr_review_agents.diff import parse_unified_diff
from pr_review_agents.pipeline import ReviewConfig


def api_error(status: int, body: object = None, headers: dict | None = None):
    req = httpx.Request("POST", "https://llm.test/v1/chat/completions")
    resp = httpx.Response(status, request=req, headers=headers or {})
    err = openai.APIStatusError("boom", response=resp, body=body)
    err.status_code = status  # SDK sets this from the response; be explicit for any version
    return err


class Flaky:
    def __init__(self, *failures):
        self.failures = list(failures)
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return text("ok")


@pytest.fixture
def no_sleep(monkeypatch):
    waits: list[float] = []

    async def fake_sleep(s):
        waits.append(s)

    monkeypatch.setattr("pr_review_agents.llm.asyncio.sleep", fake_sleep)
    return waits


def test_retries_transient_errors_with_backoff(no_sleep):
    inner = Flaky(api_error(503), api_error(429))
    resp = asyncio.run(ResilientLLM(inner, base_delay=2).complete([], []))
    assert resp.content == "ok" and inner.calls == 3
    assert 2 <= no_sleep[0] < 3 and 4 <= no_sleep[1] < 5


def test_honours_provider_retry_hints(no_sleep):
    gemini_body = [{"error": {"details": [{"retryDelay": "17s"}]}}]
    inner = Flaky(api_error(429, body=gemini_body), api_error(503, headers={"retry-after": "5"}))
    asyncio.run(ResilientLLM(inner).complete([], []))
    assert 17 <= no_sleep[0] < 18 and 5 <= no_sleep[1] < 6


def test_fails_fast_on_long_waits_and_non_retryable_errors(no_sleep):
    quota = Flaky(api_error(429, body="retryDelay: '42568s'"))
    llm = ResilientLLM(quota)
    with pytest.raises(LLMUnavailableError, match=r"wait 11\.8h"):
        asyncio.run(llm.complete([], []))
    with pytest.raises(LLMUnavailableError, match=r"wait 11\.8h"):  # circuit open: no API call
        asyncio.run(llm.complete([], []))
    assert quota.calls == 1
    with pytest.raises(LLMUnavailableError, match=r"wait 10min"):
        asyncio.run(ResilientLLM(Flaky(api_error(429, body="retryDelay: '600s'"))).complete([], []))
    with pytest.raises(openai.APIStatusError):
        asyncio.run(ResilientLLM(Flaky(api_error(400))).complete([], []))
    with pytest.raises(ValueError):
        asyncio.run(ResilientLLM(Flaky(ValueError("bug"))).complete([], []))
    with pytest.raises(LLMUnavailableError, match="after 3 attempts"):
        asyncio.run(ResilientLLM(Flaky(*[api_error(503)] * 5), max_retries=2).complete([], []))
    assert no_sleep == sorted(no_sleep)  # exponential, never shrinking


def test_non_completion_response_is_reported_once():
    class StubEndpoint:
        calls = 0

        async def complete(self, messages, tools):
            self.calls += 1
            return "OK".choices  # what OpenAICompatClient hits when the SDK returns a str

    stub = StubEndpoint()
    llm = ResilientLLM(stub)
    for _ in range(2):
        with pytest.raises(LLMUnavailableError, match="check OPENAI_BASE_URL"):
            asyncio.run(llm.complete([], []))
    assert stub.calls == 1


def test_rpm_throttle_spaces_requests():
    llm = ResilientLLM(Flaky(), rpm=600)  # one request per 0.1s

    async def burst():
        start = time.monotonic()
        await asyncio.gather(*(llm.complete([], []) for _ in range(4)))
        return time.monotonic() - start

    assert asyncio.run(burst()) >= 0.28


def test_report_marks_review_failed_when_every_reviewer_fails():
    def boom(_):
        return RuntimeError("quota")

    llm = RoutedLLM({"triage": boom, "bug": boom, "security": boom, "test-gap": boom})
    pr = PullRequest("t", "", parse_unified_diff(SAMPLE_DIFF))
    report = asyncio.run(ReviewPipeline(llm, config=ReviewConfig(use_context_agent=False)).run(pr))
    assert report.review_failed
    assert report.failed_reviewers == ["bug", "security", "test-gap"]

    llm = RoutedLLM(
        {"triage": boom, "bug": [text({"findings": []})], "security": boom, "test-gap": boom}
    )
    report = asyncio.run(ReviewPipeline(llm, config=ReviewConfig(use_context_agent=False)).run(pr))
    assert not report.review_failed and report.failed_reviewers == ["security", "test-gap"]
