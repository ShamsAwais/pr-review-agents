"""Minimal async GitHub REST client: load PRs, find related PRs, post reviews and labels."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any

import httpx
from subagent_orchestrator import Tool, tool

from .diff import FileDiff, parse_patch
from .models import PullRequest

log = logging.getLogger(__name__)

API_URL = "https://api.github.com"


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"GitHub API {status}: {message}")
        self.status = status


class GitHubClient:
    def __init__(
        self,
        token: str | None,
        base_url: str = API_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ):
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "pr-review-agents",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport or httpx.AsyncHTTPTransport(retries=2),
        )

    async def __aenter__(self) -> GitHubClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        resp = await self._http.request(method, url, **kwargs)
        if resp.status_code >= 400:
            try:
                msg = resp.json().get("message", resp.text)
            except ValueError:
                msg = resp.text
            raise GitHubError(resp.status_code, msg)
        return resp

    async def _paginate(self, url: str, limit: int = 3000, **params: Any) -> list[dict]:
        items: list[dict] = []
        page = 1
        while len(items) < limit:
            resp = await self._request("GET", url, params={**params, "per_page": 100, "page": page})
            batch = resp.json()
            items.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        return items[:limit]

    # --- reading -------------------------------------------------------------------------

    async def load_pull_request(self, repo: str, number: int) -> PullRequest:
        pr = (await self._request("GET", f"/repos/{repo}/pulls/{number}")).json()
        raw_files = await self._paginate(f"/repos/{repo}/pulls/{number}/files")
        files = []
        for f in raw_files:
            status = {"removed": "deleted", "added": "added", "renamed": "renamed"}.get(
                f["status"], "modified"
            )
            patch = f.get("patch")
            files.append(
                FileDiff(
                    path=f["filename"],
                    status=status,
                    old_path=f.get("previous_filename"),
                    hunks=parse_patch(patch) if patch else [],
                    binary=patch is None and f.get("changes", 0) > 0,
                )
            )
        return PullRequest(
            title=pr.get("title") or "",
            body=pr.get("body") or "",
            files=files,
            repo=repo,
            number=number,
            head_sha=pr["head"]["sha"],
            base_ref=pr["base"]["ref"],
            author=(pr.get("user") or {}).get("login"),
        )

    async def get_file(self, repo: str, path: str, ref: str | None = None) -> str:
        params = {"ref": ref} if ref else {}
        data = (await self._request("GET", f"/repos/{repo}/contents/{path}", params=params)).json()
        if isinstance(data, list):
            return "\n".join(
                sorted(f"{e['name']}/" if e["type"] == "dir" else e["name"] for e in data)
            )
        if data.get("encoding") == "base64":
            return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        return data.get("content") or ""

    async def related_prs(
        self, repo: str, path: str, exclude: int | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Recent merged/closed PRs whose commits touched `path`."""
        commits = (
            await self._request(
                "GET", f"/repos/{repo}/commits", params={"path": path, "per_page": 10}
            )
        ).json()
        seen: dict[int, dict[str, Any]] = {}
        for c in commits:
            if len(seen) >= limit:
                break
            prs = (await self._request("GET", f"/repos/{repo}/commits/{c['sha']}/pulls")).json()
            for p in prs:
                if p["number"] != exclude and p["number"] not in seen:
                    seen[p["number"]] = {
                        "number": p["number"],
                        "title": p["title"],
                        "state": p["state"],
                        "merged_at": p.get("merged_at"),
                        "url": p["html_url"],
                        "body": (p.get("body") or "")[:500],
                    }
        return list(seen.values())[:limit]

    async def list_review_comments(self, repo: str, number: int) -> list[dict]:
        return await self._paginate(f"/repos/{repo}/pulls/{number}/comments")

    async def list_reviews(self, repo: str, number: int) -> list[dict]:
        return await self._paginate(f"/repos/{repo}/pulls/{number}/reviews")

    # --- writing -------------------------------------------------------------------------

    async def create_review(
        self, repo: str, number: int, commit_id: str | None, body: str, comments: list[dict]
    ) -> dict:
        payload: dict[str, Any] = {"body": body, "event": "COMMENT", "comments": comments}
        if commit_id:
            payload["commit_id"] = commit_id
        resp = await self._request("POST", f"/repos/{repo}/pulls/{number}/reviews", json=payload)
        return resp.json()

    async def add_labels(self, repo: str, number: int, labels: list[str]) -> None:
        if labels:
            await self._request(
                "POST", f"/repos/{repo}/issues/{number}/labels", json={"labels": labels}
            )


def github_repo_tools(client: GitHubClient, repo: str, ref: str | None) -> list[Tool]:
    """Read-only repository tools backed by the contents API (when no local checkout exists)."""

    @tool
    async def read_file(path: str, start_line: int = 1, end_line: int = 400) -> str:
        """Read a text file in the repository at the PR head (1-based, inclusive line range)."""
        lines = (await client.get_file(repo, path.lstrip("/"), ref)).splitlines()
        selected = lines[start_line - 1 : end_line]
        return "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start=start_line))

    @tool
    async def list_dir(path: str = "") -> str:
        """List a directory in the repository at the PR head. Directories end with '/'."""
        return await client.get_file(repo, path.strip("/").removeprefix("."), ref)

    return [read_file, list_dir]


def related_prs_tool(client: GitHubClient, repo: str, exclude: int | None) -> Tool:
    async def related_prs(paths: list[str]) -> str:
        results = await asyncio.gather(
            *(client.related_prs(repo, str(p), exclude=exclude, limit=3) for p in paths[:5]),
            return_exceptions=True,
        )
        lines = []
        for p, res in zip(paths[:5], results, strict=True):
            if isinstance(res, BaseException):
                lines.append(f"{p}: error {res}")
                continue
            lines.append(f"{p}:")
            lines += [
                f"  #{r['number']} [{r['state']}] {r['title']} - {r['body'][:200]!r}" for r in res
            ]
        return "\n".join(lines) or "no related PRs"

    # explicit schema: arrays need "items" for Gemini's OpenAI-compatible endpoint
    return Tool(
        name="related_prs",
        description="Past pull requests that touched the given file paths (max 5 paths).",
        parameters={
            "type": "object",
            "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
            "required": ["paths"],
        },
        fn=related_prs,
    )
