"""Persisting a compaction to ``CONTEXT.md``.

The user can ask the inspector to keep the compressed context on disk. What is
written is the compaction summary — the actual compressed context — under the
goal that steered it and the ideas they chose to keep.

Sections are *appended*: the file doubles as a log across compactions, and
anything the user wrote in it by hand survives. Rendering takes its timestamp
as an argument rather than reading the clock, which keeps it a pure function
its tests can pin exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from vibe.core.context_inspector.triage import Idea

CONTEXT_FILE_NAME = "CONTEXT.md"
_TITLE = "# Session context"


@dataclass(frozen=True)
class ContextFileRequest:
    """What the inspector knows at apply time; the summary arrives later."""

    goal: str
    ideas: tuple[Idea, ...]


def render_section(
    goal: str, ideas: Sequence[Idea], summary: str, when: datetime
) -> str:
    """One ``## Compacted …`` section. Empty parts print no heading at all."""
    parts = [f"## Compacted {when:%Y-%m-%d %H:%M}"]
    if goal.strip():
        parts.append(f"### Goal\n\n{goal.strip()}")
    if ideas:
        kept = "\n".join(f"- {idea.title}: {idea.detail}" for idea in ideas)
        parts.append(f"### Ideas kept\n\n{kept}")
    if summary.strip():
        parts.append(f"### Summary\n\n{summary.strip()}")
    return "\n\n".join(parts) + "\n"


def append_section(path: Path, section: str) -> None:
    """Append ``section`` to ``path``, creating the file with a title if new.

    Raises ``OSError`` when the path cannot be written: the caller reports it,
    since by then the compaction it describes has already succeeded.
    """
    if path.exists():
        existing = path.read_text()
        separator = (
            ""
            if existing.endswith("\n\n")
            else "\n"
            if existing.endswith("\n")
            else "\n\n"
        )
        with path.open("a") as handle:
            handle.write(f"{separator}{section}")
        return
    path.write_text(f"{_TITLE}\n\n{section}")
