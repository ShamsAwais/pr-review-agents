from fakes import SAMPLE_DIFF

from pr_review_agents.aggregator import AggregatorConfig, aggregate, parse_findings
from pr_review_agents.diff import parse_unified_diff
from pr_review_agents.models import Finding, PullRequest, Severity, Triage
from pr_review_agents.parsing import extract_json
from pr_review_agents.triage import apply_routing_rules, parse_triage


def pr() -> PullRequest:
    return PullRequest(title="t", body="", files=parse_unified_diff(SAMPLE_DIFF))


def f(
    path="app/db.py", line=6, sev=Severity.HIGH, cat="bug", title="Index error", conf=0.8, body=""
):
    return Finding(path, line, sev, cat, title, body, conf, reviewers=[f"{cat}-reviewer"])


# --- parsing -------------------------------------------------------------------------------


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    assert extract_json("[1, 2]") == [1, 2]
    assert extract_json("no json {here") is None
    assert extract_json(None) is None


def test_parse_findings_is_lenient():
    data = {
        "findings": [
            {"path": "a.py", "line": "3", "severity": "HIGH", "title": "x", "confidence": 2},
            {"path": "a.py", "title": "no line"},
            {"line": 1, "title": "no path"},
            {"path": "a.py", "line": "abc", "title": "bad line"},
            "garbage",
        ]
    }
    out = parse_findings(data, "bug", "bug-reviewer")
    assert [(x.line, x.severity, x.confidence) for x in out] == [
        (3, Severity.HIGH, 1.0),
        (0, Severity.LOW, 0.5),
    ]
    assert parse_findings([{"path": "a", "line": 1, "title": "t"}], "bug", "r")[0].path == "a"
    assert parse_findings("nope", "bug", "r") == []


# --- aggregation ---------------------------------------------------------------------------


def test_merges_cross_reviewer_duplicates_and_boosts_confidence():
    findings = [
        f(cat="bug", title="Unsafe SQL string formatting", conf=0.6, sev=Severity.MEDIUM),
        f(cat="security", title="SQL injection via f-string", conf=0.7, sev=Severity.CRITICAL),
    ]
    res = aggregate(findings, pr())
    assert res.merged == 1 and len(res.inline) == 1
    top = res.inline[0]
    assert top.severity == Severity.CRITICAL
    assert top.reviewers == ["bug-reviewer", "security-reviewer"]
    assert abs(top.confidence - (1 - 0.4 * 0.3)) < 1e-9


def test_keeps_distinct_findings_and_ranks_by_severity():
    findings = [
        f(line=7, title="rows[1] skips first row", sev=Severity.MEDIUM),
        f(line=5, cat="test-gap", title="No test for get_user with quotes", sev=Severity.LOW),
        f(line=6, cat="security", title="SQL injection", sev=Severity.CRITICAL),
    ]
    res = aggregate(findings, pr())
    assert [x.severity for x in res.inline] == [Severity.CRITICAL, Severity.MEDIUM, Severity.LOW]
    assert res.merged == 0


def test_filters_thresholds_and_unknown_files():
    findings = [
        f(conf=0.2, title="unsure"),
        f(sev=Severity.NIT, title="naming"),
        f(path="nope/missing.py", title="ghost"),
    ]
    res = aggregate(findings, pr())
    assert res.inline == [] and res.general == [] and res.dropped == 3


def test_path_normalisation_and_line_snapping():
    findings = [
        f(path="./app/db.py", line=12, title="near hunk"),  # snaps to 10 (window 3)
        f(path="b/db.py", line=40, title="far from hunk"),  # suffix match; outside -> general
    ]
    res = aggregate(findings, pr())
    assert [(x.path, x.line) for x in res.inline] == [("app/db.py", 10)]
    assert [(x.path, x.line) for x in res.general] == [("app/db.py", 40)]


def test_max_comments_overflow_goes_to_general():
    findings = [f(line=i, title=f"distinct issue number {i}", cat="bug") for i in (1, 5, 9)]
    for x in findings:
        x.body = x.title  # keep them dissimilar enough
    res = aggregate(findings, pr(), AggregatorConfig(max_comments=2, line_window=0))
    assert len(res.inline) == 2 and len(res.general) == 1


def test_fingerprint_ignores_line_and_case():
    assert (
        f(line=1, title="SQL Injection!").fingerprint
        == f(line=9, title="sql injection").fingerprint
    )
    assert f(title="a").fingerprint != f(title="b").fingerprint


# --- triage --------------------------------------------------------------------------------


def test_parse_triage_filters_unknown_values():
    t = parse_triage(
        {
            "summary": "s",
            "risk": "HIGH",
            "labels": ["Feature", "made-up"],
            "reviewers": ["bug", "perf"],
            "focus": {"bug": "rows[1]", "perf": "x"},
        },
        ("feature", "docs"),
    )
    assert t.risk == Severity.HIGH and t.labels == ["feature"]
    assert t.reviewers == ["bug"] and t.focus == {"bug": "rows[1]"}
    assert parse_triage("nope", ()) is None


def test_routing_adds_required_reviewers():
    t = apply_routing_rules(Triage(summary="", risk=Severity.LOW, labels=[], reviewers=[]), pr())
    # code changed -> bug; "db.py" isn't security-sensitive by path; 3 added src lines < 5
    assert t.reviewers == ["bug"]

    t = apply_routing_rules(Triage("", Severity.HIGH, [], ["bug"]), pr())
    assert t.reviewers == ["bug", "security", "test-gap"]


def test_routing_security_paths_and_docs_only():
    p = PullRequest("t", "", parse_unified_diff(SAMPLE_DIFF.replace("app/db.py", "app/auth.py")))
    t = apply_routing_rules(Triage("", Severity.LOW, [], []), p)
    assert "security" in t.reviewers and any("auth.py" in n for n in t.routing_notes)

    docs = PullRequest("t", "", [x for x in pr().files if x.path == "README.md"])
    t = apply_routing_rules(Triage("", Severity.LOW, [], ["bug", "security"]), docs)
    assert t.reviewers == []
