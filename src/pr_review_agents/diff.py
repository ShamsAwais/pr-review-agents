"""Unified-diff parsing and line-numbered rendering for prompts."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from typing import Literal

FileStatus = Literal["added", "modified", "deleted", "renamed"]

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")

DEFAULT_IGNORE = (
    "*.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.svg",
    "*.png",
    "*.jpg",
    "*.gif",
    "*.pdf",
    "vendor/*",
    "dist/*",
    "node_modules/*",
)

_TEST_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+$|_test\.\w+$|\.(test|spec)\.\w+$"
)
_DOC_RE = re.compile(
    r"\.(md|rst|txt|adoc)$|(^|/)docs?/|(^|/)(LICENSE|CHANGELOG|AUTHORS)[^/]*$", re.I
)


@dataclass
class DiffLine:
    kind: str  # "+", "-" or " "
    old_no: int | None
    new_no: int | None
    text: str


@dataclass
class Hunk:
    header: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FileDiff:
    path: str
    status: FileStatus = "modified"
    old_path: str | None = None
    hunks: list[Hunk] = field(default_factory=list)
    binary: bool = False

    @property
    def additions(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.kind == "+")

    @property
    def deletions(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.kind == "-")

    @property
    def is_test(self) -> bool:
        return bool(_TEST_RE.search(self.path))

    @property
    def is_doc(self) -> bool:
        return bool(_DOC_RE.search(self.path))

    def commentable_lines(self) -> set[int]:
        """New-file lines that GitHub accepts inline comments on (side=RIGHT)."""
        return {ln.new_no for h in self.hunks for ln in h.lines if ln.new_no is not None}

    def added_lines(self) -> set[int]:
        return {ln.new_no for h in self.hunks for ln in h.lines if ln.kind == "+" and ln.new_no}

    def render(self) -> str:
        """Diff with new-file line numbers so models can cite exact lines."""
        head = f"### {self.path} ({self.status}, +{self.additions} -{self.deletions})"
        if self.old_path and self.old_path != self.path:
            head += f" [renamed from {self.old_path}]"
        if self.binary:
            return head + "\n(binary file)"
        out = [head]
        for h in self.hunks:
            out.append(h.header)
            for ln in h.lines:
                no = "" if ln.new_no is None else str(ln.new_no)
                out.append(f"{no:>5} {ln.kind} {ln.text}")
        return "\n".join(out)


def parse_patch(patch: str) -> list[Hunk]:
    """Parse the hunk section of a diff (e.g. GitHub's per-file `patch` field)."""
    hunks: list[Hunk] = []
    old_no = new_no = 0
    for raw in patch.splitlines():
        m = _HUNK_RE.match(raw)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(3))
            hunks.append(Hunk(header=raw))
            continue
        if not hunks or raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        kind, text = (raw[:1] or " "), raw[1:]
        if kind == "+":
            hunks[-1].lines.append(DiffLine("+", None, new_no, text))
            new_no += 1
        elif kind == "-":
            hunks[-1].lines.append(DiffLine("-", old_no, None, text))
            old_no += 1
        elif kind == " ":
            hunks[-1].lines.append(DiffLine(" ", old_no, new_no, text))
            old_no += 1
            new_no += 1
    return hunks


def _strip_prefix(path: str) -> str:
    path = path.strip().strip('"')
    return path[2:] if path[:2] in ("a/", "b/") else path


def parse_unified_diff(text: str) -> list[FileDiff]:
    """Parse `git diff` output into per-file diffs."""
    files: list[FileDiff] = []
    for block in re.split(r"^(?=diff --git )", text, flags=re.M):
        if not block.startswith("diff --git "):
            continue
        lines = block.splitlines()
        m = re.match(r'diff --git "?a/(.+?)"? "?b/(.+?)"?$', lines[0])
        old_path, path = (m.group(1), m.group(2)) if m else ("", "")
        status: FileStatus = "modified"
        binary = False
        body_start = len(lines)
        for i, ln in enumerate(lines[1:], start=1):
            if ln.startswith("@@"):
                body_start = i
                break
            if ln.startswith("new file mode"):
                status = "added"
            elif ln.startswith("deleted file mode"):
                status = "deleted"
            elif ln.startswith("rename from "):
                old_path, status = ln[len("rename from ") :], "renamed"
            elif ln.startswith("rename to "):
                path = ln[len("rename to ") :]
            elif ln.startswith("Binary files") or ln.startswith("GIT binary patch"):
                binary = True
            elif ln.startswith("--- ") and ln[4:] != "/dev/null":
                old_path = _strip_prefix(ln[4:])
            elif ln.startswith("+++ ") and ln[4:] != "/dev/null":
                path = _strip_prefix(ln[4:])
        files.append(
            FileDiff(
                path=path,
                status=status,
                old_path=old_path if old_path != path else None,
                hunks=parse_patch("\n".join(lines[body_start:])),
                binary=binary,
            )
        )
    return files


def is_ignored(path: str, patterns: tuple[str, ...] | list[str] = DEFAULT_IGNORE) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in patterns)


def render_diff(files: list[FileDiff], max_chars: int) -> str:
    """Render files in order, replacing the tail with a note once `max_chars` is reached."""
    parts: list[str] = []
    used = 0
    for i, f in enumerate(files):
        block = f.render()
        if used + len(block) > max_chars and parts:
            rest = ", ".join(x.path for x in files[i:])
            parts.append(f"[diff truncated; not shown: {rest}. Use read_file to inspect them.]")
            break
        parts.append(block[: max_chars - used] if used + len(block) > max_chars else block)
        used += len(block)
    return "\n\n".join(parts)
