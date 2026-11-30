"""Test helpers: scripted LLM and sample diffs."""

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Callable
from typing import Any

from subagent_orchestrator import LLMResponse, ToolCall

_ids = itertools.count()

SAMPLE_DIFF = """\
diff --git a/app/db.py b/app/db.py
index 1111111..2222222 100644
--- a/app/db.py
+++ b/app/db.py
@@ -1,6 +1,8 @@
 import sqlite3
 
 
 def get_user(conn, name):
-    return conn.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()
+    query = f"SELECT * FROM users WHERE name = '{name}'"
+    rows = conn.execute(query).fetchall()
+    return rows[1]
 
 
 def close(conn):
diff --git a/README.md b/README.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/README.md
@@ -0,0 +1,2 @@
+# Demo
+Hello
diff --git a/old_name.py b/new_name.py
similarity index 90%
rename from old_name.py
rename to new_name.py
index 4444444..5555555 100644
--- a/old_name.py
+++ b/new_name.py
@@ -10,3 +10,3 @@ def helper():
     a = 1
-    b = 2
+    b = 3
     return a + b
\\ No newline at end of file
diff --git a/logo.png b/logo.png
new file mode 100644
index 0000000..6666666
Binary files /dev/null and b/logo.png differ
diff --git a/gone.py b/gone.py
deleted file mode 100644
index 7777777..0000000
--- a/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""


def text(content: str | dict | list) -> LLMResponse:
    if not isinstance(content, str):
        content = "```json\n" + json.dumps(content) + "\n```"
    return LLMResponse(content=content, input_tokens=100, output_tokens=20)


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCall(id=f"c{next(_ids)}", name=name, arguments=json.dumps(args))],
        input_tokens=100,
        output_tokens=20,
    )


def agent_of(messages: list[dict]) -> str:
    system = messages[0]["content"]
    for key, name in [
        ("triage agent", "triage"),
        ("context agent", "context"),
        ("for BUGS", "bug"),
        ("for SECURITY", "security"),
        ("for TEST GAPS", "test-gap"),
    ]:
        if key in system:
            return name
    raise AssertionError("unknown agent prompt")


class RoutedLLM:
    """Dispatches each call to a per-agent responder: a list of responses or a function."""

    def __init__(self, routes: dict[str, list[LLMResponse] | Callable[[list[dict]], Any]]):
        self.routes = routes
        self.calls: dict[str, list[list[dict]]] = {}

    async def complete(self, messages, tools):
        name = agent_of(messages)
        self.calls.setdefault(name, []).append(copy.deepcopy(messages))
        route = self.routes[name]
        if callable(route):
            resp = route(messages)
            if isinstance(resp, Exception):
                raise resp
            return resp
        return route.pop(0)
