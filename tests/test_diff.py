from fakes import SAMPLE_DIFF

from pr_review_agents.diff import is_ignored, parse_patch, parse_unified_diff, render_diff


def files_by_path():
    return {f.path: f for f in parse_unified_diff(SAMPLE_DIFF)}


def test_parses_statuses_and_paths():
    files = files_by_path()
    assert set(files) == {"app/db.py", "README.md", "new_name.py", "logo.png", "gone.py"}
    assert files["app/db.py"].status == "modified"
    assert files["README.md"].status == "added"
    assert files["new_name.py"].status == "renamed"
    assert files["new_name.py"].old_path == "old_name.py"
    assert files["logo.png"].binary
    assert files["gone.py"].status == "deleted"


def test_line_numbers_and_counts():
    db = files_by_path()["app/db.py"]
    assert (db.additions, db.deletions) == (3, 1)
    assert db.added_lines() == {5, 6, 7}
    assert db.commentable_lines() == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    renamed = files_by_path()["new_name.py"]
    assert renamed.added_lines() == {11}
    assert files_by_path()["gone.py"].commentable_lines() == set()


def test_render_shows_new_line_numbers():
    out = files_by_path()["app/db.py"].render()
    assert "    6 +     rows = conn.execute(query).fetchall()" in out
    assert "      -     return conn.execute(" in out


def test_render_diff_truncates_with_note():
    files = parse_unified_diff(SAMPLE_DIFF)
    out = render_diff(files, max_chars=400)
    assert "diff truncated" in out and "gone.py" in out


def test_parse_patch_github_style():
    hunks = parse_patch("@@ -1,2 +1,3 @@ def f():\n a\n+b\n c")
    assert [(ln.kind, ln.new_no) for ln in hunks[0].lines] == [(" ", 1), ("+", 2), (" ", 3)]


def test_ignore_patterns():
    assert is_ignored("web/package-lock.json")
    assert is_ignored("poetry.lock")
    assert is_ignored("dist/app.js")
    assert not is_ignored("src/app.py")


def test_test_and_doc_detection():
    from pr_review_agents.diff import FileDiff

    assert FileDiff("tests/test_x.py").is_test
    assert FileDiff("src/foo.test.ts").is_test
    assert FileDiff("pkg/foo_test.go").is_test
    assert not FileDiff("src/testing_utils.py").is_test
    assert FileDiff("docs/guide.rst").is_doc
    assert not FileDiff("src/app.py").is_doc
