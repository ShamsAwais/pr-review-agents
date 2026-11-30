"""Core data types shared across the pipeline."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from .diff import FileDiff


class Severity(IntEnum):
    NIT = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: Any, default: Severity | None = None) -> Severity:
        try:
            return cls[str(value).strip().upper()]
        except KeyError:
            return default if default is not None else cls.LOW

    @property
    def label(self) -> str:
        return self.name.lower()


REVIEWERS = ("bug", "security", "test-gap")


@dataclass
class Finding:
    path: str
    line: int
    severity: Severity
    category: str  # one of REVIEWERS
    title: str
    body: str
    confidence: float = 0.5
    suggestion: str | None = None
    reviewers: list[str] = field(default_factory=list)

    @property
    def fingerprint(self) -> str:
        """Stable id used to avoid re-posting the same comment; line-independent on purpose."""
        title = re.sub(r"[^a-z0-9]+", " ", self.title.lower()).strip()
        raw = f"{self.path}|{self.category}|{title}"
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "severity": self.severity.label,
            "category": self.category,
            "title": self.title,
            "body": self.body,
            "confidence": round(self.confidence, 3),
            "suggestion": self.suggestion,
            "reviewers": self.reviewers,
            "fingerprint": self.fingerprint,
        }


@dataclass
class Triage:
    summary: str
    risk: Severity
    labels: list[str]
    reviewers: list[str]
    focus: dict[str, str] = field(default_factory=dict)
    routing_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "risk": self.risk.label,
            "labels": self.labels,
            "reviewers": self.reviewers,
            "focus": self.focus,
            "routing_notes": self.routing_notes,
        }


@dataclass
class PullRequest:
    title: str
    body: str
    files: list[FileDiff]
    repo: str | None = None  # "owner/name"
    number: int | None = None
    head_sha: str | None = None
    base_ref: str | None = None
    author: str | None = None

    def file(self, path: str) -> FileDiff | None:
        return next((f for f in self.files if f.path == path), None)
