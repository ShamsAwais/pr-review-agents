"""The review pipeline: triage + context -> parallel reviewers -> aggregator."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from typing import Any

from subagent_orchestrator import Agent, AgentResult, AgentSpec, LLMClient, Tool, Usage

from .agents import DEFAULT_LABELS, context_spec, reviewer_spec, triage_spec
from .aggregator import AggregateResult, AggregatorConfig, aggregate, parse_findings
from .cost import estimate_cost
from .diff import DEFAULT_IGNORE, is_ignored, render_diff
from .models import Finding, PullRequest, Triage
from .parsing import extract_json
from .triage import apply_routing_rules, fallback_triage, parse_triage

log = logging.getLogger(__name__)


@dataclass
class ReviewConfig:
    max_parallel: int = 3
    max_diff_chars: int = 60_000
    triage_diff_chars: int = 15_000
    labels: tuple[str, ...] = DEFAULT_LABELS
    ignore: tuple[str, ...] = DEFAULT_IGNORE
    use_context_agent: bool = True
    context_max_steps: int = 10
    reviewer_max_steps: int = 10
    agent_timeout_s: float = 300
    aggregator: AggregatorConfig = field(default_factory=AggregatorConfig)


@dataclass
class ReviewReport:
    pr: PullRequest
    triage: Triage
    context: str
    findings: list[Finding]  # raw reviewer output, before aggregation
    result: AggregateResult
    agent_results: list[AgentResult]
    errors: list[str]
    model: str = ""
    failed_reviewers: list[str] = field(default_factory=list)

    @property
    def review_failed(self) -> bool:
        """Reviewers were needed but none produced usable output; don't post such a review."""
        return bool(self.triage.reviewers) and set(self.failed_reviewers) >= set(
            self.triage.reviewers
        )

    @property
    def usage(self) -> Usage:
        total = Usage()
        for r in self.agent_results:
            total = total + r.total_usage
        return total

    @property
    def cost_usd(self) -> float | None:
        return estimate_cost(self.usage, self.model)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.pr.repo,
            "number": self.pr.number,
            "head_sha": self.pr.head_sha,
            "triage": self.triage.to_dict(),
            "inline": [f.to_dict() for f in self.result.inline],
            "general": [f.to_dict() for f in self.result.general],
            "raw_findings": len(self.findings),
            "merged": self.result.merged,
            "dropped": self.result.dropped,
            "context": self.context,
            "errors": self.errors,
            "failed_reviewers": self.failed_reviewers,
            "model": self.model,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "total_tokens": self.usage.total,
                "cost_usd": self.cost_usd,
            },
            "agents": [
                {
                    "agent": r.agent,
                    "stop_reason": r.stop_reason,
                    "steps": r.steps,
                    "tokens": r.usage.total,
                    "peak_context": r.peak_context_tokens,
                }
                for r in self.agent_results
            ],
        }


class ReviewPipeline:
    """Reviews one PR.

    `repo_tools` are read-only code tools (local `file_tools` or GitHub-backed) shared by the
    context agent and reviewers. `context_tools` are extra tools only the context agent gets,
    e.g. `related_prs` or retrievers built with `retriever_tool`.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        model: str = "",
        repo_tools: list[Tool] | None = None,
        context_tools: list[Tool] | None = None,
        config: ReviewConfig | None = None,
    ):
        self.llm = llm
        self.model = model
        self.repo_tools = repo_tools or []
        self.context_tools = context_tools or []
        self.config = config or ReviewConfig()

    async def run(self, pr: PullRequest) -> ReviewReport:
        cfg = self.config
        pr = replace(pr, files=[f for f in pr.files if not is_ignored(f.path, cfg.ignore)])
        sem = asyncio.Semaphore(cfg.max_parallel)
        results: list[AgentResult] = []
        errors: list[str] = []

        async def run_agent(spec: AgentSpec, task: str) -> AgentResult | None:
            async with sem:
                try:
                    res = await Agent(spec, self.llm).run(task)
                except Exception as e:  # one failing agent must not sink the whole review
                    log.warning(
                        "agent %s failed: %s: %s",
                        spec.name,
                        type(e).__name__,
                        e,
                        exc_info=log.isEnabledFor(logging.DEBUG),
                    )
                    errors.append(f"{spec.name}: {type(e).__name__}: {e}")
                    return None
            results.append(res)
            if res.stop_reason != "completed":
                errors.append(f"{spec.name}: stopped early ({res.stop_reason})")
            return res

        has_code = any(not f.is_doc and not f.binary for f in pr.files)
        want_context = (
            cfg.use_context_agent and has_code and bool(self.repo_tools or self.context_tools)
        )
        triage_res, context_res = await asyncio.gather(
            run_agent(
                triage_spec(cfg.labels, cfg.agent_timeout_s),
                self._pr_block(pr, cfg.triage_diff_chars),
            ),
            run_agent(
                context_spec(
                    [*self.repo_tools, *self.context_tools],
                    cfg.context_max_steps,
                    cfg.agent_timeout_s,
                ),
                self._pr_block(pr, cfg.max_diff_chars),
            )
            if want_context
            else _none(),
        )

        triage = parse_triage(extract_json(triage_res.output), cfg.labels) if triage_res else None
        if triage is None:
            triage = fallback_triage("no triage result" if triage_res is None else "bad JSON")
        triage = apply_routing_rules(triage, pr)
        context = context_res.output.strip() if context_res else ""

        diff_block = self._pr_block(pr, cfg.max_diff_chars)
        reviewer_runs = await asyncio.gather(
            *(
                run_agent(
                    reviewer_spec(
                        kind, self.repo_tools, cfg.reviewer_max_steps, cfg.agent_timeout_s
                    ),
                    self._reviewer_task(kind, diff_block, triage, context),
                )
                for kind in triage.reviewers
            )
        )

        findings: list[Finding] = []
        failed: list[str] = []
        for kind, res in zip(triage.reviewers, reviewer_runs, strict=True):
            if res is None:
                failed.append(kind)
                continue
            data = extract_json(res.output)
            if data is None:
                errors.append(f"{res.agent}: could not parse findings JSON")
                failed.append(kind)
                continue
            findings.extend(parse_findings(data, kind, res.agent))

        result = aggregate([replace(f) for f in findings], pr, cfg.aggregator)
        return ReviewReport(
            pr=pr,
            triage=triage,
            context=context,
            findings=findings,
            result=result,
            agent_results=results,
            errors=errors,
            failed_reviewers=failed,
            model=self.model,
        )

    @staticmethod
    def _pr_block(pr: PullRequest, max_diff_chars: int) -> str:
        files = "\n".join(
            f"- {f.path} ({f.status}, +{f.additions} -{f.deletions})" for f in pr.files
        )
        return (
            "<pr>\n"
            f"Title: {pr.title}\n"
            f"Author: {pr.author or 'unknown'}\n"
            f"Description:\n{(pr.body or '(none)')[:4000]}\n\n"
            f"Changed files:\n{files or '(none)'}\n\n"
            "Diff (left column = new-file line number):\n"
            f"{render_diff(pr.files, max_diff_chars)}\n"
            "</pr>"
        )

    @staticmethod
    def _reviewer_task(kind: str, pr_block: str, triage: Triage, context: str) -> str:
        parts = [pr_block]
        if triage.summary:
            parts.append(f"Triage summary: {triage.summary}\nRisk: {triage.risk.label}")
        if triage.focus.get(kind):
            parts.append(f"Focus for you: {triage.focus[kind]}")
        if context:
            parts.append(f"Context brief from the context agent:\n{context}")
        return "\n\n".join(parts)


async def _none() -> None:
    return None
