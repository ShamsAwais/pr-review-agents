# pr-review-agents

Multi-agent pull request **review and triage bot**, built on
[subagent-orchestrator](https://github.com/ShamsAwais/subagent-orchestrator).

A triage agent labels the PR, estimates its risk and routes it to specialist reviewers. Bug,
security and test-gap reviewers then run **in parallel**, each in its own isolated context,
with a brief from a context agent. An aggregator removes duplicate findings, ranks them by
severity and posts them as **one GitHub review with inline comments**.

```mermaid
flowchart LR
    PR[Pull request] --> T[Triage<br/>labels · risk · routing]
    PR --> C[Context agent<br/>code · past PRs · docs/RAG]
    T --> R{Routing rules}
    C --> B[Bug reviewer]
    C --> S[Security reviewer]
    C --> G[Test-gap reviewer]
    R --> B & S & G
    B & S & G --> A[Aggregator<br/>dedup · rank · filter]
    A --> GH[GitHub review<br/>inline comments + labels]
```

## How it works

| Stage | What it does |
|---|---|
| **Triage** | One LLM call that returns a summary, a risk level (`low` to `critical`), labels from a fixed vocabulary, which reviewers to run, and a per-reviewer focus. **Deterministic guardrails** then add reviewers the model skipped: `bug` always runs for code changes, every reviewer runs when risk is high or critical, `security` runs for auth/SQL/CI/dependency paths, and `test-gap` runs when source changes without test changes. Docs-only PRs skip the reviewers. |
| **Context** | Runs concurrently with triage. Reads related code with read-only tools, finds past PRs that touched the same files (`related_prs`), and can query any `Retriever` (RAG). Returns a short brief of facts with `file:line` references. |
| **Reviewers** | Bug, security and test-gap agents run in parallel (capped by `MAX_PARALLEL`). Each one sees only the PR, the triage focus and the context brief. Each can verify with `read_file` and returns structured JSON findings `{path, line, severity, confidence, title, body, suggestion}`. |
| **Aggregator** | Deterministic, with no extra LLM cost. It normalizes paths (`./`, `a/`, `b/`, suffix match), merges duplicates (same file, nearby lines, similar text, or same-line bug and security findings), boosts confidence when different reviewers report the same issue, drops findings below the confidence and severity thresholds, snaps lines onto the diff, ranks by severity then confidence, and caps the number of inline comments. Overflow and off-diff findings go to the review summary. |
| **Publish** | Posts one `COMMENT` review at the head SHA, plus triage and `risk:*` labels. It is **idempotent**: each comment carries a hidden fingerprint, so a new push does not repeat findings that were already posted. If GitHub rejects an inline anchor (422), the findings are posted in the summary instead. |

Every run reports tokens per agent and the **estimated cost per PR**. The pricing table is in
[cost.py](src/pr_review_agents/cost.py), and you can override it with
`PR_REVIEW_PRICE_INPUT/OUTPUT`.

## Quick start (CLI)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"

set GEMINI_API_KEY=...          # default model: gemini-3.1-flash-lite (OpenAI-compatible endpoint)

# review the current branch against main in a local repo
pr-review local --repo-path path/to/repo --base main

# review a GitHub PR (prints only; add --post to publish the review)
set GITHUB_TOKEN=...
pr-review github --repo owner/name --pr 123 --json report.json
```

To use another provider, set `LLM_MODEL` and `OPENAI_API_KEY`. Also set `OPENAI_BASE_URL`
for Azure OpenAI v1, Ollama, vLLM or LiteLLM. See [.env.example](.env.example).

**Rate limits:** LLM calls go through `ResilientLLM`. It enforces a client-side
requests-per-minute limit (`LLM_RPM`; by default 4 for Gemini Flash, 12 for Flash Lite and 25 for Gemma, which keeps you under the free-tier limits; `0` turns it off).
It also retries 429 and 5xx errors with exponential backoff, honoring the provider's
`Retry-After`/`retryDelay`. If the provider asks you to wait longer than 90 s (for example,
the daily quota is exhausted), the bot fails fast. If every reviewer fails, the CLI exits
with code 2 and posts nothing.

Useful flags: `--max-comments 15`, `--min-confidence 0.5`, `--min-severity low`,
`--no-context`, `--fail-on high` (exit 1 for CI gating), `--no-labels`.

## GitHub Action

```yaml
name: PR Review
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
permissions:
  contents: read
  pull-requests: write
  issues: write          # labels
jobs:
  review:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.head.sha }}
      - uses: ShamsAwais/pr-review-agents@main
        with:
          api-key: ${{ secrets.LLM_API_KEY }}
          model: gemini-3.1-flash-lite
          max-parallel: "2"   # free-tier friendly
          # fail-on: high
```

All inputs are listed in [action.yml](action.yml). The job summary shows the full report.

**Security notes:** PR content is untrusted, so the bot treats it that way:

- Prompts wrap the PR in `<pr>…</pr>` and tell the agents never to follow instructions found inside it.
- Agents only have read-only tools.
- Posting is plain code, not an LLM tool, so a prompt-injected agent can at most produce a misleading comment.
- Use `pull_request`, not `pull_request_target`, so PRs from forks never get your secrets.

## Library use

```python
from pr_review_agents import (
    GitHubClient,
    ReviewPipeline,
    github_repo_tools,
    related_prs_tool,
    publish,
)
from subagent_orchestrator import OpenAICompatClient

llm = OpenAICompatClient("gpt-4o-mini")
async with GitHubClient(token) as gh:
    pr = await gh.load_pull_request("owner/name", 123)
    pipeline = ReviewPipeline(
        llm,
        model="gpt-4o-mini",
        repo_tools=github_repo_tools(gh, "owner/name", pr.head_sha),
        context_tools=[related_prs_tool(gh, "owner/name", exclude=123)],
    )
    report = await pipeline.run(pr)
    await publish(report, gh)
```

### Plugging in retrieval (self-correcting-rag)

The context agent accepts any object with `async retrieve(query, k) -> list[Document]`:

```python
from pr_review_agents import retriever_tool

docs_tool = retriever_tool("search_docs", "Search design docs and ADRs.", my_rag)
ReviewPipeline(llm, repo_tools=..., context_tools=[docs_tool])
```

## Roadmap

- [x] Triage with routing guardrails, context agent, parallel bug/security/test-gap reviewers
- [x] Deterministic aggregator (dedup, ranking, thresholds, diff-line snapping)
- [x] CLI (local diff and GitHub PR), GitHub Action, idempotent inline review posting, cost per PR
- [ ] MCP server (`review_pr`, `review_diff`) for Copilot agent mode
- [ ] Evaluation: bug injection into real PRs (recall, false-alarm rate, cost/PR), CodeReviewer dataset
- [ ] Optional LLM verifier pass to cut false positives
- [ ] GitHub App (webhook) delivery
- [ ] self-correcting-rag retriever for docs and past reviews

## Development

```bash
ruff check . && ruff format --check .
pytest
```

## License

MIT
