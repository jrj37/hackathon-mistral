"""Bottom-panel screen for reviewing and triaging the context before compaction."""

from __future__ import annotations

from collections.abc import Sequence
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
from vibe.core.context_inspector.breakdown import ContextBreakdown, ItemKind
from vibe.core.context_inspector.triage import (
    TRIAGE_ACTIONS,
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


def _format_tokens(tokens: int) -> str:
    if tokens >= _THOUSAND:
        return f"{tokens / _THOUSAND:.1f}k"
    return str(tokens)


class ContextInspectorApp(VimNavigationMixin, Vertical):
    """Shows where the context went and what compaction would do with it."""

    can_focus = True
    can_focus_children = False

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        Binding("space", "cycle_action", "Cycle action", show=False),
        Binding("k", "set_keep", "Keep", show=False),
        Binding("s", "set_summarize", "Summarize", show=False),
        Binding("d", "set_drop", "Drop", show=False),
        Binding("enter", "apply", "Apply", show=False),
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("q", "cancel", "Cancel", show=False),
    ]

    class Apply(Message):
        """User accepted the triage; carries the resulting plan."""

        def __init__(self, actions: dict[str, TriageAction]) -> None:
            super().__init__()
            self.actions = actions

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
        self._selected = 0
        self._proposal_pending = True
        self._proposal_failed = False
        self._row_widgets: list[NoMarkupStatic] = []
        self._summary_widget: NoMarkupStatic | None = None
        self._status_widget: NoMarkupStatic | None = None
        self._footer_widget: NoMarkupStatic | None = None

    def compose(self) -> ComposeResult:
        self._summary_widget = NoMarkupStatic("", classes="context-inspector-summary")
        yield self._summary_widget
        self._status_widget = NoMarkupStatic("", classes="context-inspector-status")
        yield self._status_widget
        with VerticalScroll(id="context-inspector-rows"):
            for _ in self._items:
                row = NoMarkupStatic("", classes="context-inspector-row")
                self._row_widgets.append(row)
                yield row
        self._footer_widget = NoMarkupStatic("", classes="context-inspector-footer")
        yield self._footer_widget
        yield Static(
            shortcut_hint(
                f"{shortcut('↑↓')} pick  {shortcut('Space')} cycle  "
                f"{shortcut('k')} keep  {shortcut('s')} summarize  "
                f"{shortcut('d')} drop  {shortcut('Enter')} apply  "
                f"{shortcut('Esc')} cancel"
            ),
            classes="context-inspector-help",
        )

    async def on_mount(self) -> None:
        self._render_all()
        self.focus()

    def apply_proposal(self, proposal: TriageProposal) -> None:
        """Fill in the model's suggestions once they arrive (may never happen)."""
        self._proposal_pending = False
        self._proposal_failed = proposal.failed
        if not proposal.failed:
            self._actions.update(proposal.actions)
            self._reasons = dict(proposal.reasons)
        self._render_all()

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
            if (self._context_limit)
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
        else:
            text = "Mistral's suggestion is pre-filled. Adjust anything you like."
        self._status_widget.update(text)

    def _render_rows(self) -> None:
        for index, (item, widget) in enumerate(
            zip(self._items, self._row_widgets, strict=True)
        ):
            action = self._actions.get(item.id, "summarize")
            cursor = "›" if index == self._selected else " "
            reason = self._reasons.get(item.id, "")
            line = (
                f"{cursor} [{_ACTION_LABELS[action]:>4}] "
                f"{_format_tokens(item.tokens):>6}  {item.label}"
            )
            if reason:
                line += f"  — {reason}"
            widget.update(line)

            for cls in (*_ACTION_CLASSES.values(), "context-inspector-selected"):
                widget.remove_class(cls)
            widget.add_class(_ACTION_CLASSES[action])
            if index == self._selected:
                widget.add_class("context-inspector-selected")

    def _render_footer(self) -> None:
        if self._footer_widget is None:
            return
        plan = build_plan(self._breakdown, self._actions, self._messages)
        after = projected_tokens(self._breakdown, plan)
        self._footer_widget.update(
            f"After compaction: ~{_format_tokens(self._breakdown.total_tokens)} → "
            f"~{_format_tokens(after)} tokens  "
            f"(kept {_format_tokens(plan.preserved_tokens)}, "
            f"dropped {_format_tokens(plan.purged_tokens)})"
        )

    def _set_action(self, action: TriageAction) -> None:
        if not self._items:
            return
        self._actions[self._items[self._selected].id] = action
        self._render_rows()
        self._render_footer()

    def action_move_up(self) -> None:
        if self._items:
            self._selected = (self._selected - 1) % len(self._items)
            self._render_rows()

    def action_move_down(self) -> None:
        if self._items:
            self._selected = (self._selected + 1) % len(self._items)
            self._render_rows()

    def action_cycle_action(self) -> None:
        if not self._items:
            return
        current = self._actions.get(self._items[self._selected].id, "summarize")
        nxt = TRIAGE_ACTIONS[(TRIAGE_ACTIONS.index(current) + 1) % len(TRIAGE_ACTIONS)]
        self._set_action(nxt)

    def action_set_keep(self) -> None:
        self._set_action("verbatim")

    def action_set_summarize(self) -> None:
        self._set_action("summarize")

    def action_set_drop(self) -> None:
        self._set_action("purge")

    def action_apply(self) -> None:
        self.post_message(self.Apply(dict(self._actions)))

    def action_cancel(self) -> None:
        self.post_message(self.Cancel())

    def on_key(self, event: events.Key) -> None:
        self._handle_vim_navigation_key(event)
