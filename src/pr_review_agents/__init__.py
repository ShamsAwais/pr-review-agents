"""Multi-agent pull request review and triage bot."""

from .aggregator import AggregateResult, AggregatorConfig, aggregate, parse_findings
from .context import Document, Retriever, retriever_tool
from .diff import FileDiff, parse_patch, parse_unified_diff
from .github import GitHubClient, github_repo_tools, related_prs_tool
from .llm import LLMUnavailableError, ResilientLLM
from .models import REVIEWERS, Finding, PullRequest, Severity, Triage
from .pipeline import ReviewConfig, ReviewPipeline, ReviewReport
from .publish import PublishResult, publish

__all__ = [
    "REVIEWERS",
    "AggregateResult",
    "AggregatorConfig",
    "Document",
    "FileDiff",
    "Finding",
    "GitHubClient",
    "LLMUnavailableError",
    "PublishResult",
    "PullRequest",
    "ResilientLLM",
    "Retriever",
    "ReviewConfig",
    "ReviewPipeline",
    "ReviewReport",
    "Severity",
    "Triage",
    "aggregate",
    "github_repo_tools",
    "parse_findings",
    "parse_patch",
    "parse_unified_diff",
    "publish",
    "related_prs_tool",
    "retriever_tool",
]

__version__ = "0.1.0"
