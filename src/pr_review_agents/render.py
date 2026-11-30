"""Markdown rendering for inline comments, review summaries and CLI output."""

from __future__ import annotations

import re

from .models import Finding, Severity
from .pipeline import ReviewReport

ICONS = {
    Severity.CRITICAL: "🔴",
    Severity.HIGH: "🟠",
    Severity.MEDIUM: "🟡",
    Severity.LOW: "🔵",
    Severity.NIT: "⚪",
}
MARKER = "pr-review-agents"
_FP_RE = re.compile(r"<!-- pr-review-agents:fp=([0-9a-f]+) -->")


def fingerprint_marker(f: Finding) -> str:
    return f"<!-- {MARKER}:fp={f.fingerprint} -->"


def fingerprints_in(text: str | None) -> set[str]:
    return set(_FP_RE.findall(text or ""))


def comment_body(f: Finding) -> str:
    parts = [f"{ICONS[f.severity]} **[{f.severity.label}] {f.category}: {f.title}**", f.body]
    if f.suggestion:
        parts.append(f"**Suggested fix:**\n{f.suggestion}")
    parts.append(
        f"<sub>{MARKER} · {', '.join(f.reviewers)} · confidence {f.confidence:.2f}</sub>\n"
        + fingerprint_marker(f)
    )
    return "\n\n".join(p for p in parts if p)


def _finding_line(f: Finding, with_markers: bool) -> str:
    line = (
        f"- {ICONS[f.severity]} **[{f.severity.label}] {f.category}** `{f.path}:{f.line}` "
        f"{f.title} _(confidence {f.confidence:.2f})_"
    )
    return line + (f" {fingerprint_marker(f)}" if with_markers else "")


def review_body(report: ReviewReport, extra: list[Finding] | None = None) -> str:
    """Summary posted as the review body. `extra` = findings that could not be posted inline."""
    t = report.triage
    r = report.result
    lines = [f"## 🤖 {MARKER} review", ""]
    if t.summary:
        lines += [t.summary, ""]
    lines.append(f"**Risk:** {ICONS[t.risk]} {t.risk.label}")
    if t.labels:
        lines.append(f"**Labels:** {', '.join(t.labels)}")
    lines.append(f"**Reviewers run:** {', '.join(t.reviewers) or 'none'}")
    if t.routing_notes:
        lines.append(f"**Routing:** {'; '.join(t.routing_notes)}")
    lines.append("")

    counts = {s: 0 for s in Severity}
    for f in [*r.inline, *r.general]:
        counts[f.severity] += 1
    found = ", ".join(f"{ICONS[s]} {n} {s.label}" for s, n in reversed(counts.items()) if n)
    lines.append(f"**Findings:** {found or 'none'} ({len(r.inline)} inline)")

    general = [*r.general, *(extra or [])]
    if general:
        lines += ["", "### Findings outside the diff", ""]
        lines += [_finding_line(f, with_markers=True) for f in general]

    if report.errors:
        lines += ["", "<details><summary>Agent warnings</summary>", ""]
        lines += [f"- {e}" for e in report.errors]
        lines += ["", "</details>"]

    u = report.usage
    cost = f", ~${report.cost_usd:.4f}" if report.cost_usd is not None else ""
    lines += [
        "",
        f"<sub>{report.model or 'model'} · {u.total:,} tokens ({u.input_tokens:,} in / "
        f"{u.output_tokens:,} out){cost} · {r.merged} duplicates merged, {r.dropped} dropped</sub>",
    ]
    return "\n".join(lines)


def report_markdown(report: ReviewReport) -> str:
    """Full report for terminals and job summaries: summary plus every inline finding."""
    out = [review_body(report)]
    if report.result.inline:
        out += ["", "### Inline findings", ""]
        for f in report.result.inline:
            out.append(_finding_line(f, with_markers=False))
            out.append(f"  {f.body}")
            if f.suggestion:
                out.append(f"  Fix: {f.suggestion}")
    return "\n".join(out)
