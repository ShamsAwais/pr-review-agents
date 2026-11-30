import asyncio
import json

import httpx
from fakes import SAMPLE_DIFF

from pr_review_agents import GitHubClient, publish
from pr_review_agents.aggregator import AggregateResult
from pr_review_agents.diff import parse_unified_diff
from pr_review_agents.github import github_repo_tools, related_prs_tool
from pr_review_agents.models import Finding, PullRequest, Severity, Triage
from pr_review_agents.pipeline import ReviewReport
from pr_review_agents.render import fingerprint_marker

PATCH = "@@ -1,2 +1,3 @@\n a\n+b\n c"


class FakeGitHub:
    def __init__(self, existing_comments=(), existing_reviews=(), reject_inline=False):
        self.existing_comments = list(existing_comments)
        self.existing_reviews = list(existing_reviews)
        self.reject_inline = reject_inline
        self.posted: list[dict] = []
        self.labels: list[str] = []
        self.requests: list[httpx.Request] = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        p = req.url.path
        if req.method == "GET" and p == "/repos/o/r/pulls/7":
            return httpx.Response(200, json={
                "title": "T", "body": None, "head": {"sha": "abc"}, "base": {"ref": "main"},
                "user": {"login": "dev"},
            })  # fmt: skip
        if p == "/repos/o/r/pulls/7/files":
            page = int(req.url.params["page"])
            if page == 1:
                return httpx.Response(200, json=[
                    {"filename": f"f{i}.py", "status": "modified", "patch": PATCH, "changes": 1}
                    for i in range(100)
                ])  # fmt: skip
            return httpx.Response(200, json=[
                {"filename": "new.py", "status": "renamed", "previous_filename": "old.py",
                 "patch": PATCH, "changes": 1},
                {"filename": "img.png", "status": "added", "changes": 1},
                {"filename": "gone.py", "status": "removed", "patch": "@@ -1 +0,0 @@\n-x"},
            ])  # fmt: skip
        if p == "/repos/o/r/pulls/7/comments":
            return httpx.Response(200, json=self.existing_comments)
        if p == "/repos/o/r/pulls/7/reviews" and req.method == "GET":
            return httpx.Response(200, json=self.existing_reviews)
        if p == "/repos/o/r/pulls/7/reviews" and req.method == "POST":
            payload = json.loads(req.content)
            if self.reject_inline and payload["comments"]:
                return httpx.Response(422, json={"message": "Line could not be resolved"})
            self.posted.append(payload)
            return httpx.Response(200, json={"id": 1})
        if p == "/repos/o/r/issues/7/labels":
            self.labels = json.loads(req.content)["labels"]
            return httpx.Response(200, json=[])
        if p == "/repos/o/r/contents/src/a.py":
            import base64

            return httpx.Response(200, json={
                "encoding": "base64", "content": base64.b64encode(b"l1\nl2\nl3").decode()
            })  # fmt: skip
        if p == "/repos/o/r/commits":
            return httpx.Response(200, json=[{"sha": "s1"}, {"sha": "s2"}])
        if p.startswith("/repos/o/r/commits/") and p.endswith("/pulls"):
            n = 3 if "s1" in p else 7
            return httpx.Response(200, json=[{
                "number": n, "title": f"PR {n}", "state": "closed", "merged_at": "x",
                "html_url": "u", "body": "why",
            }])  # fmt: skip
        return httpx.Response(404, json={"message": f"unexpected {req.method} {p}"})


def client(fake: FakeGitHub) -> GitHubClient:
    return GitHubClient("tok", transport=httpx.MockTransport(fake.handler))


def test_load_pull_request_paginates_and_maps_statuses():
    fake = FakeGitHub()
    pr = asyncio.run(client(fake).load_pull_request("o/r", 7))
    assert len(pr.files) == 103 and pr.head_sha == "abc" and pr.author == "dev" and pr.body == ""
    by = {f.path: f for f in pr.files}
    assert by["new.py"].status == "renamed" and by["new.py"].old_path == "old.py"
    assert by["img.png"].binary and by["gone.py"].status == "deleted"
    assert by["f0.py"].added_lines() == {2}
    assert fake.requests[0].headers["Authorization"] == "Bearer tok"


def test_repo_and_related_pr_tools():
    fake = FakeGitHub()
    gh = client(fake)
    read_file, _ = github_repo_tools(gh, "o/r", "abc")
    assert asyncio.run(read_file.run(path="/src/a.py", start_line=2, end_line=3)) == "2: l2\n3: l3"
    assert fake.requests[-1].url.params["ref"] == "abc"

    rel = related_prs_tool(gh, "o/r", exclude=7)
    assert rel.parameters["properties"]["paths"]["items"] == {"type": "string"}
    out = asyncio.run(rel.run(paths=["src/a.py"]))
    assert "#3 [closed] PR 3" in out and "#7" not in out


def report(inline, general=()) -> ReviewReport:
    pr = PullRequest("t", "", parse_unified_diff(SAMPLE_DIFF), repo="o/r", number=7, head_sha="abc")
    triage = Triage("sum", Severity.HIGH, ["feature"], ["bug"])
    return ReviewReport(pr, triage, "", [], AggregateResult(list(inline), list(general)), [], [])


def finding(title, line=6):
    return Finding(
        "app/db.py", line, Severity.HIGH, "bug", title, "body", 0.9, reviewers=["bug-reviewer"]
    )


def test_publish_posts_review_and_labels():
    fake = FakeGitHub()
    res = asyncio.run(publish(report([finding("A")], [finding("B", 99)]), client(fake)))
    assert res.posted_review and res.inline_posted == 1
    (review,) = fake.posted
    assert review["commit_id"] == "abc" and review["event"] == "COMMENT"
    assert review["comments"][0] | {"body": None} == {
        "path": "app/db.py", "line": 6, "side": "RIGHT", "body": None
    }  # fmt: skip
    assert "`app/db.py:99` B" in review["body"]
    assert fake.labels == ["feature", "risk:high"]


def test_publish_skips_already_posted_findings():
    a, b = finding("A"), finding("B", 99)
    fake = FakeGitHub(
        existing_comments=[{"body": f"old {fingerprint_marker(a)}"}],
        existing_reviews=[{"body": f"pr-review-agents review {fingerprint_marker(b)}"}],
    )
    res = asyncio.run(publish(report([a], [b]), client(fake), labels=False))
    assert not res.posted_review and res.skipped_existing == 2 and fake.posted == []

    fake.existing_reviews = []  # first run of the bot: always post a summary
    res = asyncio.run(publish(report([a], [b]), client(fake), labels=False))
    assert res.posted_review and fake.posted[0]["comments"] == []


def test_publish_falls_back_to_summary_when_inline_rejected():
    fake = FakeGitHub(reject_inline=True)
    res = asyncio.run(publish(report([finding("Inline one")]), client(fake), labels=False))
    assert res.fell_back_to_summary and res.inline_posted == 0
    assert fake.posted[0]["comments"] == [] and "Inline one" in fake.posted[0]["body"]
