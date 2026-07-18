from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from vibe.core.context_inspector.context_file import (
    CONTEXT_FILE_NAME,
    append_section,
    render_section,
)
from vibe.core.context_inspector.triage import Idea

_WHEN = datetime(2026, 7, 18, 14, 37)


def _ideas() -> tuple[Idea, ...]:
    return (
        Idea(id="i0", title="Keep the purge keyed", detail="Indices shift.", keep=True),
    )


def test_section_carries_goal_ideas_and_summary():
    section = render_section(
        goal="Ship the inspector",
        ideas=_ideas(),
        summary="The user reviewed the context.",
        when=_WHEN,
    )
    assert section.startswith("## Compacted 2026-07-18 14:37")
    assert "Ship the inspector" in section
    assert "- Keep the purge keyed: Indices shift." in section
    assert "The user reviewed the context." in section


def test_empty_goal_and_ideas_leave_no_dangling_headings():
    """A section with nothing to say under a heading must not print it."""
    section = render_section(goal="", ideas=(), summary="Just the summary.", when=_WHEN)
    assert "Goal" not in section
    assert "Ideas" not in section
    assert "Just the summary." in section


def test_first_write_creates_the_file_with_a_title():
    path = Path("CONTEXT.md")
    append_section(path, render_section("g", (), "first", _WHEN))
    text = path.read_text()
    assert text.startswith("# Session context")
    assert "first" in text


def test_second_write_appends_and_keeps_the_earlier_entry():
    """The file is a log across compactions — never a rewrite."""
    path = Path("CONTEXT.md")
    append_section(path, render_section("g", (), "first", _WHEN))
    append_section(path, render_section("g", (), "second", _WHEN))
    text = path.read_text()
    assert "first" in text
    assert "second" in text
    assert text.count("# Session context") == 1
    assert text.index("first") < text.index("second")


def test_handwritten_content_survives_a_write():
    path = Path("CONTEXT.md")
    path.write_text("# My notes\n\nDo not clobber me.\n")
    append_section(path, render_section("g", (), "compacted", _WHEN))
    text = path.read_text()
    assert "Do not clobber me." in text
    assert "compacted" in text


def test_unwritable_target_raises_oserror_for_the_caller_to_report():
    """The UI needs a failure it can catch — compaction has already landed."""
    directory = Path("a-directory")
    directory.mkdir()
    with pytest.raises(OSError):
        append_section(directory, render_section("g", (), "s", _WHEN))


def test_file_name_is_context_md():
    assert CONTEXT_FILE_NAME == "CONTEXT.md"


@pytest.fixture(autouse=True)
def _in_tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
