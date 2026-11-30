"""`pr-review` command line interface.

Examples:
    pr-review local --repo-path . --base origin/main
    pr-review local --diff-file change.diff
    pr-review github --repo owner/name --pr 123 [--post]
    pr-review github --from-event --workspace $GITHUB_WORKSPACE --post   # inside GitHub Actions

Env: LLM_MODEL (default gemini-3.1-flash-lite), GEMINI_API_KEY or OPENAI_API_KEY, OPENAI_BASE_URL,
GITHUB_TOKEN, MAX_PARALLEL, LLM_RPM (default: free-tier-safe per Google model, 0 = off),
PR_REVIEW_PRICE_INPUT / PR_REVIEW_PRICE_OUTPUT (USD per 1M tokens).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from subagent_orchestrator import OpenAICompatClient, Tool, file_tools

from .aggregator import AggregatorConfig
from .diff import parse_unified_diff
from .github import GitHubClient, github_repo_tools, related_prs_tool
from .llm import ResilientLLM
from .models import PullRequest, Severity
from .pipeline import ReviewConfig, ReviewPipeline, ReviewReport
from .publish import publish
from .render import report_markdown

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.1-flash-lite"


def default_rpm(model: str) -> float:
    """Free-tier-safe requests/minute for Google models (slightly under the published limits)."""
    name = model.lower().removeprefix("models/")
    if name.startswith("gemma"):
        return 25  # 30 RPM
    if name.startswith("gemini"):
        return 12 if "lite" in name else 4  # Flash Lite: 15 RPM, Flash: 5 RPM
    return 0


def make_llm() -> tuple[ResilientLLM, str]:
    model = os.environ.get("LLM_MODEL") or DEFAULT_MODEL
    google = model.lower().removeprefix("models/").startswith(("gemini", "gemma"))
    base_url = os.environ.get("OPENAI_BASE_URL") or (GEMINI_BASE_URL if google else None)
    keys = ("GEMINI_API_KEY", "OPENAI_API_KEY") if google else ("OPENAI_API_KEY", "GEMINI_API_KEY")
    api_key = next((os.environ[k] for k in keys if os.environ.get(k)), None)
    if not api_key:
        sys.exit(f"Set {' or '.join(keys)} for model {model}.")
    # LLM_RPM overrides the per-model default; LLM_RPM=0 disables throttling.
    env_rpm = os.environ.get("LLM_RPM")
    rpm = float(env_rpm) if env_rpm else default_rpm(model)
    inner = OpenAICompatClient(model, api_key=api_key, base_url=base_url, max_retries=0)
    return ResilientLLM(inner, rpm=rpm or None), model


def make_config(args: argparse.Namespace) -> ReviewConfig:
    return ReviewConfig(
        max_parallel=int(os.environ.get("MAX_PARALLEL", "3")),
        use_context_agent=not args.no_context,
        aggregator=AggregatorConfig(
            min_confidence=args.min_confidence,
            min_severity=Severity.parse(args.min_severity),
            max_comments=args.max_comments,
        ),
    )


def _git(repo: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *argv], check=True, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    ).stdout  # fmt: skip


def load_local_pr(args: argparse.Namespace) -> PullRequest:
    repo = Path(args.repo_path).resolve()
    if args.diff_file:
        diff = Path(args.diff_file).read_text(encoding="utf-8", errors="replace")
        title = args.title or Path(args.diff_file).name
        body = ""
    else:
        diff = _git(repo, "diff", "--no-color", "-M", f"{args.base}...{args.head}")
        log = _git(repo, "log", "--format=%s%n%n%b", f"{args.base}..{args.head}").strip()
        title = args.title or (log.splitlines()[0] if log else "local changes")
        body = log
    return PullRequest(title=title, body=body, files=parse_unified_diff(diff))


def _event_pr() -> tuple[str, int]:
    path = os.environ.get("GITHUB_EVENT_PATH")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not path or not repo:
        sys.exit("--from-event needs GITHUB_EVENT_PATH and GITHUB_REPOSITORY (GitHub Actions).")
    event = json.loads(Path(path).read_text(encoding="utf-8"))
    number = (event.get("pull_request") or {}).get("number") or event.get("number")
    if not number:
        sys.exit("The triggering event is not a pull_request event.")
    return repo, int(number)


async def run_local(args: argparse.Namespace) -> ReviewReport:
    llm, model = make_llm()
    pr = load_local_pr(args)
    tools = [] if args.diff_file and not args.repo_path_given else file_tools(args.repo_path)
    return await ReviewPipeline(llm, model=model, repo_tools=tools, config=make_config(args)).run(
        pr
    )


async def run_github(args: argparse.Namespace) -> ReviewReport:
    repo, number = _event_pr() if args.from_event else (args.repo, args.pr)
    if not repo or not number:
        sys.exit("Pass --repo and --pr, or --from-event.")
    llm, model = make_llm()
    async with GitHubClient(os.environ.get("GITHUB_TOKEN")) as gh:
        pr = await gh.load_pull_request(repo, number)
        repo_tools: list[Tool] = (
            file_tools(args.workspace)
            if args.workspace
            else github_repo_tools(gh, repo, pr.head_sha)
        )
        pipeline = ReviewPipeline(
            llm,
            model=model,
            repo_tools=repo_tools,
            context_tools=[related_prs_tool(gh, repo, exclude=number)],
            config=make_config(args),
        )
        report = await pipeline.run(pr)
        if args.post and report.review_failed:
            print("not posting: every reviewer failed (see warnings above)", file=sys.stderr)
        elif args.post:
            res = await publish(report, gh, labels=not args.no_labels)
            print(
                f"posted review={res.posted_review} inline={res.inline_posted} "
                f"skipped_existing={res.skipped_existing} labels={res.labels}"
                + (" (inline rejected, summary only)" if res.fell_back_to_summary else ""),
                file=sys.stderr,
            )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pr-review", description="Multi-agent pull request review.")
    sub = p.add_subparsers(dest="mode", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--json", metavar="PATH", help="write the full report as JSON")
        sp.add_argument("--max-comments", type=int, default=15)
        sp.add_argument("--min-confidence", type=float, default=0.5)
        sp.add_argument("--min-severity", default="low", choices=[s.label for s in Severity])
        sp.add_argument("--no-context", action="store_true", help="skip the context agent")
        sp.add_argument(
            "--fail-on",
            choices=[s.label for s in Severity],
            help="exit 1 if any finding has at least this severity",
        )
        sp.add_argument("-v", "--verbose", action="store_true")

    loc = sub.add_parser("local", help="review a local git range or a diff file")
    loc.add_argument("--repo-path", default=None, help="repository root (default: .)")
    loc.add_argument("--base", default="main")
    loc.add_argument("--head", default="HEAD")
    loc.add_argument("--diff-file")
    loc.add_argument("--title")
    common(loc)

    gh = sub.add_parser("github", help="review a GitHub pull request")
    gh.add_argument("--repo", help="owner/name")
    gh.add_argument("--pr", type=int)
    gh.add_argument("--from-event", action="store_true", help="read the PR from GITHUB_EVENT_PATH")
    gh.add_argument("--workspace", help="local checkout of the PR (enables local file tools)")
    gh.add_argument("--post", action="store_true", help="post the review and labels to GitHub")
    gh.add_argument("--no-labels", action="store_true")
    common(gh)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.mode == "local":
            args.repo_path_given = args.repo_path is not None
            args.repo_path = args.repo_path or "."
            report = asyncio.run(run_local(args))
        else:
            report = asyncio.run(run_github(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    md = report_markdown(report)
    print(md)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if report.review_failed:
        print(
            "error: every reviewer failed; check the LLM provider (rate limits/quota/overload), "
            "lower MAX_PARALLEL or LLM_RPM, or try another LLM_MODEL",
            file=sys.stderr,
        )
        return 2

    if args.fail_on:
        threshold = Severity.parse(args.fail_on)
        if any(f.severity >= threshold for f in [*report.result.inline, *report.result.general]):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
