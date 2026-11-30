"""LLM client wrapper: client-side rate limiting and patient retries for 429/5xx."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from typing import Any

import openai
from subagent_orchestrator import LLMClient, LLMResponse

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_RETRY_DELAY_RE = re.compile(r"retry(?:Delay|_delay)?\W+(\d+(?:\.\d+)?)s", re.I)


class LLMUnavailableError(RuntimeError):
    """The provider kept failing (rate limit, quota or overload) after all retries."""


class ResilientLLM:
    """Wraps an LLMClient with a shared requests-per-minute limit and exponential backoff.

    Free tiers (e.g. Gemini) return 429 for per-minute quotas and 503 when overloaded; the
    SDK's built-in retries give up within seconds, so the inner client should use
    `max_retries=0` and let this wrapper wait long enough (honouring the provider's
    `retryDelay` / `Retry-After` hints).
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        rpm: float | None = None,
        max_retries: int = 6,
        base_delay: float = 2.0,
        max_delay: float = 90.0,
    ):
        self.inner = inner
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._lock = asyncio.Lock()
        self._next_slot = 0.0
        self._blocked_until = 0.0
        self._blocked_reason = ""

    async def _throttle(self) -> None:
        if not self.min_interval:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            await asyncio.sleep(wait)

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            if time.monotonic() < self._blocked_until:  # quota exhausted: don't hit the API again
                raise LLMUnavailableError(self._blocked_reason)
            await self._throttle()
            try:
                return await self.inner.complete(messages, tools)
            except AttributeError as e:
                # The OpenAI SDK returns the raw body as `str` for non-JSON replies (e.g. a stub
                # "OK" from a retired endpoint), and the client then fails on `.choices`.
                if "choices" not in str(e):
                    raise
                self._blocked_until = float("inf")
                self._blocked_reason = (
                    "endpoint did not return a chat completion; check OPENAI_BASE_URL / LLM_MODEL"
                )
                raise LLMUnavailableError(self._blocked_reason) from e
            except Exception as e:
                status = _status(e)
                if status is None and not isinstance(e, openai.APIConnectionError):
                    raise
                if status is not None and status not in RETRYABLE_STATUS:
                    raise
                hint = _retry_hint(e)
                if hint is not None and hint > self.max_delay:
                    self._blocked_until = time.monotonic() + hint
                    self._blocked_reason = (
                        f"provider asks to wait {_duration(hint)} (quota exhausted?): {_short(e)}"
                    )
                    raise LLMUnavailableError(self._blocked_reason) from e
                if attempt == self.max_retries:
                    raise LLMUnavailableError(
                        f"gave up after {attempt + 1} attempts: {_short(e)}"
                    ) from e
                delay = hint if hint is not None else self.base_delay * 2**attempt
                delay = min(self.max_delay, delay) + random.uniform(0, 1)
                log.warning(
                    "LLM %s, retrying in %.0fs (%d/%d)",
                    status or type(e).__name__,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")


def _status(e: BaseException) -> int | None:
    status = getattr(e, "status_code", None)
    return status if isinstance(status, int) else None


def _retry_hint(e: BaseException) -> float | None:
    response = getattr(e, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        pass
    m = _RETRY_DELAY_RE.search(f"{getattr(e, 'body', '')} {e}")
    return float(m.group(1)) if m else None


def _duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f}h"
    if seconds >= 120:
        return f"{seconds / 60:.0f}min"
    return f"{seconds:.0f}s"


def _short(e: BaseException) -> str:
    text = re.sub(r"\s+", " ", str(e))
    return text[:300]
