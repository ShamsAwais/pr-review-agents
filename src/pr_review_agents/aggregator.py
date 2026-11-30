"""Turn raw reviewer findings into a deduplicated, ranked, postable set."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .models import Finding, PullRequest, Severity

_STOP = {
    "the", "and", "for", "with", "that", "this", "not", "are", "can", "may", "when", "from",
    "into", "will", "which", "could", "should", "would", "its", "has", "have", "missing",
}  # fmt: skip
_MERGE_SAME_LINE = {"bug", "security"}  # same-line bug/security findings are usually one issue


@dataclass
class AggregatorConfig:
    min_confidence: float = 0.5
    min_severity: Severity = Severity.LOW
    max_comments: int = 15
    line_window: int = 3


@dataclass
class AggregateResult:
    inline: list[Finding] = field(default_factory=list)  # posted as inline review comments
    general: list[Finding] = field(default_factory=list)  # shown in the review summary
    dropped: int = 0  # below confidence/severity thresholds or unknown file
    merged: int = 0  # duplicates folded into another finding


def parse_findings(data: Any, category: str, reviewer: str) -> list[Finding]:
    items = data.get("findings") if isinstance(data, dict) else data
    out: list[Finding] = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not it.get("path") or not it.get("title"):
            continue
        try:
            line = int(it.get("line") or 0)
            conf = float(it.get("confidence", 0.5))
        except (TypeError, ValueError):
            continue
        out.append(
            Finding(
                path=str(it["path"]),
                line=line,
                severity=Severity.parse(it.get("severity")),
                category=category,
                title=str(it["title"]).strip(),
                body=str(it.get("body") or "").strip(),
                confidence=min(max(conf, 0.0), 1.0),
                suggestion=str(it["suggestion"]).strip() or None if it.get("suggestion") else None,
                reviewers=[reviewer],
            )
        )
    return out


def aggregate(
    findings: list[Finding], pr: PullRequest, config: AggregatorConfig | None = None
) -> AggregateResult:
    cfg = config or AggregatorConfig()
    result = AggregateResult()

    located: list[Finding] = []
    for f in findings:
        path = _resolve_path(f.path, pr)
        if path is None:
            result.dropped += 1
            continue
        f.path = path
        located.append(f)

    clusters: list[Finding] = []
    for f in sorted(located, key=_rank, reverse=True):
        twin = next((c for c in clusters if _is_duplicate(c, f, cfg.line_window)), None)
        if twin is None:
            clusters.append(f)
            continue
        result.merged += 1
        if set(f.reviewers) - set(twin.reviewers):  # independent corroboration
            twin.confidence = min(0.99, 1 - (1 - twin.confidence) * (1 - f.confidence))
        else:
            twin.confidence = max(twin.confidence, f.confidence)
        twin.reviewers = sorted(set(twin.reviewers) | set(f.reviewers))
        twin.severity = max(twin.severity, f.severity)
        twin.suggestion = twin.suggestion or f.suggestion

    kept = [
        c for c in clusters
        if c.confidence >= cfg.min_confidence and c.severity >= cfg.min_severity
    ]  # fmt: skip
    result.dropped += len(clusters) - len(kept)

    for f in sorted(kept, key=_rank, reverse=True):
        line = _snap_line(f, pr, cfg.line_window)
        if line is not None and len(result.inline) < cfg.max_comments:
            f.line = line
            result.inline.append(f)
        else:
            result.general.append(f)
    return result


def _rank(f: Finding) -> tuple[int, float]:
    return (int(f.severity), f.confidence)


def _resolve_path(path: str, pr: PullRequest) -> str | None:
    p = path.strip().strip("`").replace("\\", "/")
    for prefix in ("./", "a/", "b/", "/"):
        if pr.file(p) is None and p.startswith(prefix):
            p = p[len(prefix) :]
    if pr.file(p) is not None:
        return p
    matches = [f.path for f in pr.files if f.path.endswith("/" + p) or p.endswith("/" + f.path)]
    return matches[0] if len(matches) == 1 else None


def _snap_line(f: Finding, pr: PullRequest, window: int) -> int | None:
    file = pr.file(f.path)
    lines = file.commentable_lines() if file else set()
    if f.line in lines:
        return f.line
    near = [ln for ln in lines if abs(ln - f.line) <= window]
    return min(near, key=lambda ln: (abs(ln - f.line), ln)) if near else None


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 2 and w not in _STOP}


def _is_duplicate(a: Finding, b: Finding, window: int) -> bool:
    if a.path != b.path or abs(a.line - b.line) > window:
        return False
    if (
        a.line == b.line
        and a.category != b.category
        and {a.category, b.category} <= _MERGE_SAME_LINE
    ):
        return True
    ta, tb = _tokens(a.title), _tokens(b.title)
    if ta and tb and len(ta & tb) / min(len(ta), len(tb)) >= 0.5:
        return True
    fa, fb = _tokens(f"{a.title} {a.body}"), _tokens(f"{b.title} {b.body}")
    return bool(fa and fb) and len(fa & fb) / len(fa | fb) >= 0.3
