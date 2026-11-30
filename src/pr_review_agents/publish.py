"""Post a ReviewReport to GitHub as one review with inline comments, plus labels."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from .github import GitHubClient, GitHubError
from .models import Finding
from .pipeline import ReviewReport
from .render import MARKER, comment_body, fingerprints_in, review_body

log = logging.getLogger(__name__)


@dataclass
class PublishResult:
    posted_review: bool = False
    inline_posted: int = 0
    skipped_existing: int = 0
    labels: list[str] = field(default_factory=list)
    fell_back_to_summary: bool = False


async def publish(
    report: ReviewReport,
    client: GitHubClient,
    *,
    labels: bool = True,
    risk_label_prefix: str = "risk:",
) -> PublishResult:
    pr = report.pr
    if not pr.repo or pr.number is None:
        raise ValueError("report.pr must have repo and number to publish")
    out = PublishResult()

    # Idempotency: skip findings already posted by earlier runs (e.g. on a new push).
    seen: set[str] = set()
    has_previous_review = False
    for c in await client.list_review_comments(pr.repo, pr.number):
        seen |= fingerprints_in(c.get("body"))
    for rv in await client.list_reviews(pr.repo, pr.number):
        if MARKER in (rv.get("body") or ""):
            has_previous_review = True
            seen |= fingerprints_in(rv.get("body"))

    def fresh(items: list[Finding]) -> list[Finding]:
        new = [f for f in items if f.fingerprint not in seen]
        out.skipped_existing += len(items) - len(new)
        return new

    inline = fresh(report.result.inline)
    general = fresh(report.result.general)
    if inline or general or not has_previous_review:
        comments = [
            {"path": f.path, "line": f.line, "side": "RIGHT", "body": comment_body(f)}
            for f in inline
        ]
        trimmed = _with_findings(report, general)
        try:
            await client.create_review(
                pr.repo, pr.number, pr.head_sha, review_body(trimmed), comments
            )
            out.inline_posted = len(comments)
        except GitHubError as e:
            if e.status != 422 or not comments:
                raise
            # GitHub rejects the whole review if any comment line is invalid; keep the content.
            log.warning("inline comments rejected (%s); posting summary only", e)
            await client.create_review(
                pr.repo, pr.number, pr.head_sha, review_body(trimmed, extra=inline), []
            )
            out.fell_back_to_summary = True
        out.posted_review = True

    if labels:
        out.labels = [*report.triage.labels, f"{risk_label_prefix}{report.triage.risk.label}"]
        await client.add_labels(pr.repo, pr.number, out.labels)
    return out


def _with_findings(report: ReviewReport, general: list[Finding]) -> ReviewReport:
    return replace(report, result=replace(report.result, general=general))
