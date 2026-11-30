"""Triage output parsing plus deterministic routing guardrails."""

from __future__ import annotations

import re
from typing import Any

from .models import REVIEWERS, PullRequest, Severity, Triage

# Paths where a security review is always worthwhile, regardless of what the model says.
_SECURITY_PATH_RE = re.compile(
    r"auth|login|password|passwd|secret|token|crypt|session|permission|acl|oauth|jwt|"
    r"sql|query|upload|deserial|pickle|sanitiz|\.github/workflows/|dockerfile|requirements.*\.txt|"
    r"package\.json|pyproject\.toml|go\.mod|pom\.xml|build\.gradle",
    re.I,
)


def parse_triage(data: Any, labels_vocab: tuple[str, ...] | list[str]) -> Triage | None:
    if not isinstance(data, dict):
        return None
    reviewers = [r for r in _str_list(data.get("reviewers")) if r in REVIEWERS]
    focus = data.get("focus") if isinstance(data.get("focus"), dict) else {}
    return Triage(
        summary=str(data.get("summary") or "").strip(),
        risk=Severity.parse(data.get("risk"), default=Severity.MEDIUM),
        labels=[lb for lb in _str_list(data.get("labels")) if lb in labels_vocab],
        reviewers=reviewers,
        focus={str(k): str(v) for k, v in focus.items() if k in REVIEWERS},
    )


def fallback_triage(reason: str) -> Triage:
    return Triage(
        summary="",
        risk=Severity.MEDIUM,
        labels=[],
        reviewers=list(REVIEWERS),
        routing_notes=[f"triage unavailable ({reason}); running all reviewers"],
    )


def apply_routing_rules(triage: Triage, pr: PullRequest) -> Triage:
    """Add reviewers the model skipped when cheap, explainable rules say they are needed."""
    code = [f for f in pr.files if not f.is_doc and not f.binary and f.status != "deleted"]
    chosen = set(triage.reviewers)
    notes = triage.routing_notes

    def add(kind: str, why: str) -> None:
        if kind not in chosen:
            chosen.add(kind)
            notes.append(f"+{kind}: {why}")

    if not code:
        if chosen:
            notes.append("docs/binary-only change; skipping reviewers")
        chosen.clear()
    else:
        add("bug", "code files changed")
        if triage.risk >= Severity.HIGH:
            for kind in REVIEWERS:
                add(kind, f"risk is {triage.risk.label}")
        sensitive = [f.path for f in code if _SECURITY_PATH_RE.search(f.path)]
        if sensitive:
            add("security", f"security-sensitive paths ({', '.join(sensitive[:3])})")
        src = [f for f in code if not f.is_test]
        if src and not any(f.is_test for f in code) and sum(f.additions for f in src) >= 5:
            add("test-gap", "source changed without test changes")

    triage.reviewers = [r for r in REVIEWERS if r in chosen]
    return triage


def _str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v).strip().lower() for v in value or [] if str(v).strip()]
