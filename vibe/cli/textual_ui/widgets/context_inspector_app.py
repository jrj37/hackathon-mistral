"""Bottom-panel screen for reviewing and triaging the context before compaction.

Two sections, answering two different questions. *Ideas* answers "what must
survive" — the decisions and plans the conversation produced, multi-selected by
the user. *Items* answers "where did the tokens go" — the structural breakdown,
where bulk tool output gets dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Static

from vibe.cli.textual_ui.shortcut_hints import shortcut, shortcut_hint
from vibe.cli.textual_ui.widgets.no_markup_static import NoMarkupStatic
from vibe.cli.textual_ui.widgets.vim_navigation import VimNavigationMixin
from vibe.core.context_inspector.apply import build_plan, projected_tokens
from vibe.core.context_inspector.breakdown import (
    ContextBreakdown,
    ContextItem,
    ItemKind,
)
from vibe.core.context_inspector.triage import (
    TRIAGE_ACTIONS,
    Idea,
    TriageAction,
    TriageProposal,
)
from vibe.core.types import LLMMessage

_ACTION_LABELS: dict[TriageAction, str] = {
    "verbatim": "KEEP",
    "summarize": "SUM",
    "purge": "DROP",
}
_ACTION_CLASSES: dict[TriageAction, str] = {
    "verbatim": "context-inspector-keep",
    "summarize": "context-inspector-summarize",
    "purge": "context-inspector-drop",
}
_KIND_LABELS: dict[ItemKind, str] = {
    "system_prompt": "System prompt",
    "user_message": "Your messages",
    "assistant": "Assistant replies",
    "tool_result": "Tool results",
    "compaction_summary": "Earlier summaries",
}
_THOUSAND = 1_000
_IDEA_TITLE_CHARS = 68


def _format_tokens(tokens: int) -> str:
    if tokens >= _THOUSAND:
        return f"{tokens / _THOUSAND:.1f}k"
    return str(tokens)


@dataclass
class _Row:
    """One navigable line: an idea, a structural item, or a section heading."""

    kind: str  # "heading" | "idea" | "item"
    text: str = ""
    idea: Idea | None = None
    item: ContextItem | None = None

    @property
    def selectable(self) -> bool:
        return self.kind != "heading"


class ContextInspectorApp(VimNavigationMixin, Vertical):
    """Shows where the context went and what compaction would do with it."""

    can_focus = True
    can_focus_children = False

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        Binding("space", "toggle_row", "Toggle", show=False),
        Binding("k", "set_keep", "Keep", show=False),
        Binding("s", "set_summarize", "Summarize", show=False),
        Binding("d", "set_drop", "Drop", show=False),
        Binding("a", "select_all_ideas", "All ideas", show=False),
        Binding("n", "select_no_ideas", "No ideas", show=False),
        Binding("enter", "apply", "Apply", show=False),
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("q", "cancel", "Cancel", show=False),
    ]

    class Apply(Message):
        """User accepted the triage; carries the actions and the kept ideas."""

        def __init__(
            self, actions: dict[str, TriageAction], kept_ideas: tuple[Idea, ...]
        ) -> None:
            super().__init__()
            self.actions = actions
            self.kept_ideas = kept_ideas

    class Cancel(Message):
        """User dismissed the inspector without compacting."""

    def __init__(
        self,
        breakdown: ContextBreakdown,
        messages: Sequence[LLMMessage],
        *,
        context_limit: int,
    ) -> None:
        # The id must stay "{BottomApp.value}-app": _switch_to_input_app removes
        # bottom apps by that exact selector, so a prettier id leaks the widget.
        super().__init__(id="contextinspector-app")
        self._breakdown = breakdown
        self._messages = list(messages)
        self._context_limit = context_limit
        self._items = list(breakdown.triageable_items)
        self._actions: dict[str, TriageAction] = dict(
            TriageProposal.defaults(breakdown).actions
        )
        self._reasons: dict[str, str] = {}
        self._ideas: list[Idea] = []
        self._idea_kept: dict[str, bool] = {}
        self._rows: list[_Row] = []
        self._selected = 0
        self._proposal_pending = True
        self._proposal_failed = False
        self._row_widgets: list[NoMarkupStatic] = []
        self._rows_container: VerticalScroll | None = None
        self._summary_widget: NoMarkupStatic | None = None
        self._status_widget: NoMarkupStatic | None = None
        self._footer_widget: NoMarkupStatic | None = None

    # ---- composition -------------------------------------------------

    def compose(self) -> ComposeResult:
        self._summary_widget = NoMarkupStatic("", classes="context-inspector-summary")
        yield self._summary_widget
        self._status_widget = NoMarkupStatic("", classes="context-inspector-status")
        yield self._status_widget
        self._rows_container = VerticalScroll(id="context-inspector-rows")
        yield self._rows_container
        self._footer_widget = NoMarkupStatic("", classes="context-inspector-footer")
        yield self._footer_widget
        yield Static(
            shortcut_hint(
                f"{shortcut('↑↓')} pick  {shortcut('Space')} toggle  "
                f"{shortcut('a')}/{shortcut('n')} all/no ideas  "
                f"{shortcut('k')} keep  {shortcut('s')} sum  {shortcut('d')} drop  "
                f"{shortcut('Enter')} apply  {shortcut('Esc')} cancel"
            ),
            classes="context-inspector-help",
        )

    async def on_mount(self) -> None:
        await self._rebuild_rows()
        self.focus()

    # ---- state -------------------------------------------------------

    def _build_row_model(self) -> list[_Row]:
        rows: list[_Row] = []
        if self._ideas:
            rows.append(
                _Row("heading", f"Ideas to carry forward ({len(self._ideas)} found)")
            )
            rows.extend(_Row("idea", idea=idea) for idea in self._ideas)
            rows.append(_Row("heading", "Where the tokens are"))
        rows.extend(_Row("item", item=item) for item in self._items)
        return rows

    async def _rebuild_rows(self) -> None:
        self._rows = self._build_row_model()
        self._selected = self._first_selectable()
        if self._rows_container is None:
            return
        await self._rows_container.remove_children()
        self._row_widgets = [
            NoMarkupStatic("", classes="context-inspector-row") for _ in self._rows
        ]
        if self._row_widgets:
            await self._rows_container.mount_all(self._row_widgets)
        self._render_all()

    def _first_selectable(self) -> int:
        return next((i for i, row in enumerate(self._rows) if row.selectable), 0)

    def apply_proposal(self, proposal: TriageProposal) -> None:
        """Fill in the model's suggestions once they arrive (may never happen)."""
        self._proposal_pending = False
        self._proposal_failed = proposal.failed
        if not proposal.failed:
            self._actions.update(proposal.actions)
            self._reasons = dict(proposal.reasons)
        self._ideas = list(proposal.ideas)
        self._idea_kept = {idea.id: idea.keep for idea in self._ideas}
        self.call_later(self._rebuild_rows)

    def kept_ideas(self) -> tuple[Idea, ...]:
        return tuple(
            idea for idea in self._ideas if self._idea_kept.get(idea.id, idea.keep)
        )

    # ---- rendering ---------------------------------------------------

    def _render_all(self) -> None:
        self._render_summary()
        self._render_status()
        self._render_rows()
        self._render_footer()

    def _render_summary(self) -> None:
        if self._summary_widget is None:
            return
        total = self._breakdown.total_tokens
        share = (
            f" ({round(100 * total / self._context_limit)}% of window)"
            if self._context_limit
            else ""
        )
        parts = [f"Context: {_format_tokens(total)} tokens{share}"]
        for kind, kind_tokens in sorted(
            self._breakdown.kind_totals.items(), key=lambda kv: -kv[1]
        ):
            if not kind_tokens:
                continue
            percent = round(100 * kind_tokens / total) if total else 0
            parts.append(
                f"  {_KIND_LABELS.get(kind, kind)}: "
                f"{_format_tokens(kind_tokens)} ({percent}%)"
            )
        self._summary_widget.update("\n".join(parts))

    def _render_status(self) -> None:
        if self._status_widget is None:
            return
        if self._proposal_pending:
            text = "Asking Mistral what to keep…  (you can already choose)"
        elif self._proposal_failed:
            text = "Proposal unavailable — defaults applied, choose freely."
        elif not self._ideas:
            text = "No distinct ideas found. Adjust the items below as you like."
        else:
            kept = len(self.kept_ideas())
            text = (
                f"{kept}/{len(self._ideas)} ideas kept. "
                "Space toggles, a/n select all or none."
            )
        self._status_widget.update(text)

    def _idea_line(self, row: _Row, cursor: str) -> str:
        idea = row.idea
        assert idea is not None
        mark = "[x]" if self._idea_kept.get(idea.id, idea.keep) else "[ ]"
        title = idea.title
        if len(title) > _IDEA_TITLE_CHARS:
            title = title[: _IDEA_TITLE_CHARS - 1] + "…"
        return f"{cursor} {mark}  {title}"

    def _item_line(self, row: _Row, cursor: str) -> str:
        item = row.item
        assert item is not None
        action = self._actions.get(item.id, "summarize")
        line = (
            f"{cursor} [{_ACTION_LABELS[action]:>4}] "
            f"{_format_tokens(item.tokens):>6}  {item.label}"
        )
        reason = self._reasons.get(item.id, "")
        if reason:
            line += f"  — {reason}"
        return line

    def _render_rows(self) -> None:
        for index, (row, widget) in enumerate(
            zip(self._rows, self._row_widgets, strict=True)
        ):
            cursor = "›" if index == self._selected else " "
            for cls in (
                *_ACTION_CLASSES.values(),
                "context-inspector-selected",
                "context-inspector-heading",
                "context-inspector-idea-kept",
            ):
                widget.remove_class(cls)

            if row.kind == "heading":
                widget.update(row.text)
                widget.add_class("context-inspector-heading")
                continue

            if row.kind == "idea" and row.idea is not None:
                widget.update(self._idea_line(row, cursor))
                if self._idea_kept.get(row.idea.id, row.idea.keep):
                    widget.add_class("context-inspector-idea-kept")
            elif row.item is not None:
                widget.update(self._item_line(row, cursor))
                widget.add_class(
                    _ACTION_CLASSES[self._actions.get(row.item.id, "summarize")]
                )

            if index == self._selected:
                widget.add_class("context-inspector-selected")

    def _render_footer(self) -> None:
        if self._footer_widget is None:
            return
        plan = build_plan(
            self._breakdown, self._actions, self._messages, self.kept_ideas()
        )
        after = projected_tokens(self._breakdown, plan)
        self._footer_widget.update(
            f"After compaction: ~{_format_tokens(self._breakdown.total_tokens)} → "
            f"~{_format_tokens(after)} tokens  "
            f"(kept {_format_tokens(plan.preserved_tokens)}, "
            f"dropped {_format_tokens(plan.purged_tokens)})"
        )

    # ---- actions -----------------------------------------------------

    def _current_row(self) -> _Row | None:
        if 0 <= self._selected < len(self._rows):
            row = self._rows[self._selected]
            return row if row.selectable else None
        return None

    def _move(self, step: int) -> None:
        if not self._rows:
            return
        index = self._selected
        for _ in range(len(self._rows)):
            index = (index + step) % len(self._rows)
            if self._rows[index].selectable:
                self._selected = index
                break
        self._render_rows()

    def action_move_up(self) -> None:
        self._move(-1)

    def action_move_down(self) -> None:
        self._move(1)

    def _set_action(self, action: TriageAction) -> None:
        row = self._current_row()
        if row is None or row.item is None:
            return
        self._actions[row.item.id] = action
        self._render_rows()
        self._render_footer()

    def action_toggle_row(self) -> None:
        """Space: toggle an idea, cycle an item's action.

        Named ``toggle_row`` rather than ``toggle``: DOMNode already defines an
        ``action_toggle(attribute_name)`` and overriding it breaks its contract.
        """
        row = self._current_row()
        if row is None:
            return
        if row.idea is not None:
            current = self._idea_kept.get(row.idea.id, row.idea.keep)
            self._idea_kept[row.idea.id] = not current
            self._render_rows()
            self._render_status()
            self._render_footer()
            return
        if row.item is not None:
            current_action = self._actions.get(row.item.id, "summarize")
            nxt = TRIAGE_ACTIONS[
                (TRIAGE_ACTIONS.index(current_action) + 1) % len(TRIAGE_ACTIONS)
            ]
            self._set_action(nxt)

    def _set_all_ideas(self, kept: bool) -> None:
        if not self._ideas:
            return
        self._idea_kept = {idea.id: kept for idea in self._ideas}
        self._render_rows()
        self._render_status()
        self._render_footer()

    def action_select_all_ideas(self) -> None:
        self._set_all_ideas(True)

    def action_select_no_ideas(self) -> None:
        self._set_all_ideas(False)

    def action_set_keep(self) -> None:
        self._set_action("verbatim")

    def action_set_summarize(self) -> None:
        self._set_action("summarize")

    def action_set_drop(self) -> None:
        self._set_action("purge")

    def action_apply(self) -> None:
        self.post_message(self.Apply(dict(self._actions), self.kept_ideas()))

    def action_cancel(self) -> None:
        self.post_message(self.Cancel())

    def on_key(self, event: events.Key) -> None:
        self._handle_vim_navigation_key(event)
