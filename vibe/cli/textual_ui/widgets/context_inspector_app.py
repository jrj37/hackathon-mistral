"""Bottom-panel screen for reviewing and triaging the context before compaction.

Top to bottom: the *BEFORE* line states what the context costs right now, so
the user starts from the number they are trying to shrink. The *goal* line is
Vibe's reading of what the session is for, shown back as a question the user
can confirm or rewrite. *Recommendations* are Vibe's two aggregate moves —
summarize the narrative, remove the duplicate/obsolete/reproducible bulk —
each with the tokens it frees. *Customization* is the per-item layer: files,
ideas, and tools the user can individually mark for removal, each row carrying
its own token delta. Everything is one arrow-navigable list — items, ideas,
the CONTEXT.md checkbox, and the final *Submit* row — toggled with Enter,
Space, or a mouse click; nothing happens until Submit is activated, which
applies every choice at once. The *After compaction* line closes the screen
with the projected outcome. Applying is reversible: `context undo` restores
the pre-compaction history.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Input, Static

from vibe.cli.textual_ui.shortcut_hints import shortcut, shortcut_hint
from vibe.cli.textual_ui.widgets.no_markup_static import NoMarkupStatic
from vibe.cli.textual_ui.widgets.vim_navigation import VimNavigationMixin
from vibe.core.context_inspector.apply import (
    build_plan,
    estimated_summary_tokens,
    projected_tokens,
)
from vibe.core.context_inspector.breakdown import ContextBreakdown, ContextItem
from vibe.core.context_inspector.triage import Idea, TriageAction, TriageProposal
from vibe.core.types import LLMMessage
from vibe.core.utils.tokens import approx_token_count

_ACTION_CLASSES: dict[TriageAction, str] = {
    "verbatim": "context-inspector-keep",
    "summarize": "context-inspector-summarize",
    "purge": "context-inspector-drop",
}
_THOUSAND = 1_000
_IDEA_TITLE_CHARS = 68
_REC_REASON_WORDS = ("duplicate", "obsolete", "reproducible", "superseded")


def _format_tokens(tokens: int) -> str:
    if tokens >= _THOUSAND:
        return f"{tokens / _THOUSAND:.1f}k"
    return str(tokens)


def idea_tokens(idea: Idea) -> int:
    """What carrying this idea forward costs in the envelope."""
    return approx_token_count(f"- {idea.title}: {idea.detail}")


class _ClickableStatic(NoMarkupStatic):
    """A static line that runs a callback when clicked.

    The rows are plain text (not buttons) so keyboard navigation stays the
    primary model; the click is a shortcut to the same toggle.
    """

    def __init__(
        self,
        *args: object,
        on_press: Callable[[], None] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._on_press = on_press

    def on_click(self, event: events.Click) -> None:
        event.stop()
        if self._on_press is not None:
            self._on_press()


@dataclass
class _Row:
    """One navigable line: a heading, a recommendation bundle, an idea, an item."""

    kind: str  # "heading" | "rec" | "idea" | "item" | "context-file" | "submit"
    text: str = ""
    idea: Idea | None = None
    item: ContextItem | None = None
    rec: str = ""  # "summarize" | "remove" when kind == "rec"

    @property
    def selectable(self) -> bool:
        return self.kind != "heading"


class ContextInspectorApp(VimNavigationMixin, Vertical):
    """Goal check, Vibe's recommendations, and per-item customization."""

    can_focus = True
    # Children stay unfocusable except the goal input, which is only shown
    # (and therefore focusable) while the user edits the goal.
    can_focus_children = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False),
        Binding("down", "move_down", "Down", show=False),
        Binding("space", "toggle_row", "Toggle", show=False),
        Binding("g", "edit_goal", "Goal", show=False),
        Binding("k", "set_keep", "Keep", show=False),
        Binding("s", "set_summarize", "Summarize", show=False),
        Binding("d", "set_drop", "Drop", show=False),
        Binding("c", "toggle_context_file", "CONTEXT.md", show=False),
        # Enter selects/toggles like Space; applying happens on the Submit row.
        Binding("enter", "toggle_row", "Select", show=False),
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("q", "cancel", "Cancel", show=False),
    ]

    class Apply(Message):
        """User accepted the triage; carries actions, kept ideas, and the goal."""

        def __init__(
            self,
            actions: dict[str, TriageAction],
            kept_ideas: tuple[Idea, ...],
            goal: str = "",
            save_context_md: bool = False,
        ) -> None:
            super().__init__()
            self.actions = actions
            self.kept_ideas = kept_ideas
            self.goal = goal
            self.save_context_md = save_context_md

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
        self._goal = ""
        self._goal_edited = False
        self._save_context_md = False
        self._rec_summarize_ids: tuple[str, ...] = ()
        self._rec_remove_ids: tuple[str, ...] = ()
        self._rows: list[_Row] = []
        self._selected = 0
        self._proposal_pending = True
        self._proposal_failed = False
        self._failure_reason = ""
        self._row_widgets: list[NoMarkupStatic] = []
        self._rows_container: VerticalScroll | None = None
        self._before_widget: NoMarkupStatic | None = None
        self._projection_widget: NoMarkupStatic | None = None
        self._status_widget: NoMarkupStatic | None = None
        self._goal_input: Input | None = None

    # ---- composition -------------------------------------------------

    def compose(self) -> ComposeResult:
        self._before_widget = NoMarkupStatic("", classes="context-inspector-before")
        yield self._before_widget
        self._status_widget = NoMarkupStatic("", classes="context-inspector-status")
        yield self._status_widget
        self._rows_container = VerticalScroll(id="context-inspector-rows")
        self._rows_container.can_focus = False
        yield self._rows_container
        self._goal_input = Input(
            placeholder="Your goal for this session (Enter to confirm)",
            id="context-inspector-goal-input",
        )
        self._goal_input.display = False
        yield self._goal_input
        # The outcome closes the screen: BEFORE opens it, this line answers it.
        self._projection_widget = NoMarkupStatic(
            "", classes="context-inspector-projection"
        )
        yield self._projection_widget
        yield Static(
            shortcut_hint(
                f"{shortcut('↑↓')} pick  {shortcut('Enter')}/{shortcut('Space')} "
                "select  "
                f"{shortcut('g')} goal  "
                f"{shortcut('k')} keep  {shortcut('s')} sum  {shortcut('d')} drop  "
                f"Submit row applies  {shortcut('Esc')} cancel"
            ),
            classes="context-inspector-help",
        )

    async def on_mount(self) -> None:
        await self._rebuild_rows()
        self.focus()

    # ---- state -------------------------------------------------------

    @property
    def _editing_goal(self) -> bool:
        return self._goal_input is not None and self._goal_input.display

    def _grouped_items(self) -> list[tuple[str, list[_Row]]]:
        """Customization groups in mock order: files, ideas, tools.

        Messages are deliberately not offered per-item: the conversation itself
        is what the summary is made of, so triaging it line by line invites the
        user to gut their own thread. It stays covered by the Summarize bundle.
        """
        files = [i for i in self._items if i.is_file_target]
        tools = [
            i for i in self._items if i.kind == "tool_result" and not i.is_file_target
        ]

        groups: list[tuple[str, list[_Row]]] = []
        if files:
            groups.append(("Files", [_Row("item", item=i) for i in files]))
        if self._ideas:
            kept = len(self.kept_ideas())
            title = (
                f"Ideas ({kept}/{len(self._ideas)} kept — kept ones survive verbatim)"
            )
            groups.append((title, [_Row("idea", idea=i) for i in self._ideas]))
        if tools:
            groups.append(("Tools", [_Row("item", item=i) for i in tools]))
        return groups

    def _recommendation_rows(self) -> list[_Row]:
        # Failed proposals still carry offline heuristic bundles — only the
        # pending state has nothing to recommend yet.
        if self._proposal_pending:
            return []
        rows = []
        if self._rec_summarize_ids:
            rows.append(_Row("rec", rec="summarize"))
        if self._rec_remove_ids:
            rows.append(_Row("rec", rec="remove"))
        return rows

    def _build_row_model(self) -> list[_Row]:
        rows: list[_Row] = []
        recs = self._recommendation_rows()
        if recs:
            rows.append(_Row("heading", "Recommendations from Vibe"))
            rows.extend(recs)
        rows.append(_Row("heading", "Customization — what do YOU want to remove?"))
        for title, group_rows in self._grouped_items():
            rows.append(_Row("heading", f"  {title}"))
            rows.extend(group_rows)
        # The closing rows live in the same navigable list: arrows reach them,
        # Enter/Space/click acts on them, and only Submit commits anything.
        rows.append(_Row("context-file"))
        rows.append(_Row("submit"))
        return rows

    async def _rebuild_rows(self) -> None:
        self._rows = self._build_row_model()
        self._selected = self._first_selectable()
        if self._rows_container is None:
            return
        await self._rows_container.remove_children()

        def _presser(index: int) -> Callable[[], None]:
            return lambda: self._click_row(index)

        # Extra classes keep the closing rows styled (and queryable) apart
        # from the triage rows.
        extra_classes = {
            "context-file": " context-inspector-footer",
            "submit": " context-inspector-submit-row",
        }
        self._row_widgets = [
            _ClickableStatic(
                "",
                classes="context-inspector-row" + extra_classes.get(row.kind, ""),
                on_press=_presser(index),
            )
            for index, row in enumerate(self._rows)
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
        self._failure_reason = proposal.failure_reason
        # Applied even when the model call failed: the fallback proposal
        # carries offline heuristic suggestions, and the screen's promise is
        # that suggestions always show up.
        self._actions.update(proposal.actions)
        self._reasons = dict(proposal.reasons)
        # Bundle by the *effective* action, not just what the proposal
        # named: items the model stayed silent about still default to
        # summarize, and the user needs to see that cost too.
        self._rec_summarize_ids = tuple(
            item.id
            for item in self._items
            if self._actions.get(item.id, "summarize") == "summarize"
        )
        self._rec_remove_ids = tuple(
            item.id for item in self._items if self._actions.get(item.id) == "purge"
        )
        if proposal.goal and not self._goal_edited:
            self._goal = proposal.goal
        self._ideas = list(proposal.ideas)
        self._idea_kept = {idea.id: idea.keep for idea in self._ideas}
        self.call_later(self._rebuild_rows)

    def kept_ideas(self) -> tuple[Idea, ...]:
        return tuple(
            idea for idea in self._ideas if self._idea_kept.get(idea.id, idea.keep)
        )

    # ---- recommendation bundles --------------------------------------

    def _rec_ids(self, rec: str) -> tuple[str, ...]:
        return self._rec_remove_ids if rec == "remove" else self._rec_summarize_ids

    def _rec_applied_action(self, rec: str) -> TriageAction:
        return "purge" if rec == "remove" else "summarize"

    def _rec_state(self, rec: str) -> str:
        """Return "all" when every bundled item still follows the recommendation."""
        ids = self._rec_ids(rec)
        applied = self._rec_applied_action(rec)
        done = sum(1 for i in ids if self._actions.get(i) == applied)
        if not ids or done == len(ids):
            return "all"
        return "none" if done == 0 else "some"

    def _rec_tokens(self, rec: str) -> int:
        """Tokens the bundle frees when accepted."""
        total = sum(
            item.tokens for item in self._items if item.id in self._rec_ids(rec)
        )
        if rec == "remove":
            return total
        return max(0, total - estimated_summary_tokens(total))

    def _toggle_rec(self, rec: str) -> None:
        ids = self._rec_ids(rec)
        applied = self._rec_applied_action(rec)
        # Declining "remove" demotes to summarize; declining "summarize"
        # promotes to verbatim — each toggle steps one level of caution up.
        declined: TriageAction = "summarize" if rec == "remove" else "verbatim"
        target = declined if self._rec_state(rec) == "all" else applied
        for item_id in ids:
            self._actions[item_id] = target

    # ---- rendering ---------------------------------------------------

    def _render_all(self) -> None:
        self._render_before()
        self._render_projection()
        self._render_status()
        self._render_rows()

    def _render_before(self) -> None:
        if self._before_widget is None:
            return
        self._before_widget.update(
            f"BEFORE: ~{_format_tokens(self._breakdown.total_tokens)} tokens in context"
        )

    def _render_status(self) -> None:
        if self._status_widget is None:
            return
        if self._goal_edited:
            # The user stated the goal themselves; nothing outranks that.
            text = f'Goal — "{self._goal}"  (g to edit)'
            if self._proposal_failed:
                text += "  [model unavailable — offline suggestions]"
        elif self._proposal_pending:
            text = (
                "Vibe: what is your goal? — inferring from the conversation…  "
                "(you can already choose below)"
            )
        elif self._goal:
            text = f'Vibe: is your goal — "{self._goal}"?  (g to edit)'
            if self._proposal_failed:
                text += "  [model unavailable — offline suggestions]"
        elif self._proposal_failed:
            text = "Model unavailable — offline suggestions applied, adjust freely."
            if self._failure_reason:
                text += f"  [{self._failure_reason}]"
        else:
            text = "Vibe: no goal inferred — press g to state it."
        self._status_widget.update(text)

    def _idea_line(self, row: _Row, cursor: str) -> str:
        idea = row.idea
        assert idea is not None
        removed = not self._idea_kept.get(idea.id, idea.keep)
        mark = "[x]" if removed else "[ ]"
        title = idea.title
        if len(title) > _IDEA_TITLE_CHARS:
            title = title[: _IDEA_TITLE_CHARS - 1] + "…"
        return (
            f"{cursor}   {mark} -{_format_tokens(idea_tokens(idea)):>6} tokens  {title}"
        )

    def _item_line(self, row: _Row, cursor: str) -> str:
        item = row.item
        assert item is not None
        action = self._actions.get(item.id, "summarize")
        mark = "[x]" if action == "purge" else "[ ]"
        line = (
            f"{cursor}   {mark} -{_format_tokens(item.tokens):>6} tokens  {item.label}"
        )
        reason = self._reasons.get(item.id, "")
        if reason:
            line += f"  — {reason}"
        if action == "verbatim":
            line += "  · kept verbatim"
        return line

    def _rec_reason_summary(self) -> str:
        """The words that justify the removals, e.g. 'duplicate, obsolete'."""
        found: list[str] = []
        reasons = " ".join(
            self._reasons.get(i, "") for i in self._rec_remove_ids
        ).lower()
        for word in _REC_REASON_WORDS:
            if word in reasons and word not in found:
                found.append(word)
        return ", ".join(found) if found else "duplicate or obsolete material"

    def _rec_line(self, row: _Row, cursor: str) -> str:
        state = self._rec_state(row.rec)
        mark = {"all": "[x]", "none": "[ ]", "some": "[~]"}[state]
        count = len(self._rec_ids(row.rec))
        if row.rec == "summarize":
            what = f"Summarize — fold {count} item{'s' if count > 1 else ''} into the summary"
        else:
            what = (
                f"Remove — {count} item{'s' if count > 1 else ''} "
                f"({self._rec_reason_summary()})"
            )
        return f"{cursor} {mark} {what}   -{_format_tokens(self._rec_tokens(row.rec))} tokens"

    def _context_file_line(self, cursor: str) -> str:
        mark = "[x]" if self._save_context_md else "[ ]"
        return (
            f"{cursor}   {mark} (Optional) move the compressed context to "
            "CONTEXT.md file?"
        )

    def _submit_line(self, cursor: str) -> str:
        suffix = " + save CONTEXT.md" if self._save_context_md else ""
        return f"{cursor}  ▶ Submit — apply the choices above{suffix}"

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

            if row.kind == "rec":
                widget.update(self._rec_line(row, cursor))
                if self._rec_state(row.rec) == "all":
                    widget.add_class(_ACTION_CLASSES[self._rec_applied_action(row.rec)])
            elif row.kind == "context-file":
                widget.update(self._context_file_line(cursor))
            elif row.kind == "submit":
                widget.update(self._submit_line(cursor))
            elif row.kind == "idea" and row.idea is not None:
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

    def _render_projection(self) -> None:
        if self._projection_widget is None:
            return
        plan = build_plan(
            self._breakdown,
            self._actions,
            self._messages,
            self.kept_ideas(),
            goal=self._goal,
        )
        after = projected_tokens(self._breakdown, plan)
        self._projection_widget.update(
            f"After compaction: ~{_format_tokens(self._breakdown.total_tokens)} → "
            f"~{_format_tokens(after)} tokens  "
            "· reversible — context undo"
        )

    def _click_row(self, index: int) -> None:
        """Mouse path to the same toggle Enter/Space performs."""
        if self._editing_goal:
            return
        if not (0 <= index < len(self._rows)) or not self._rows[index].selectable:
            return
        self._selected = index
        self.focus()
        self.action_toggle_row()

    def _refresh_after_choice(self) -> None:
        # Idea toggles change the Ideas heading count, so headings re-render too.
        self._render_rows()
        self._render_status()
        self._render_projection()

    def _rerender_headings(self) -> None:
        """Recompute heading texts (the Ideas count lives in one)."""
        model = self._build_row_model()
        if len(model) == len(self._rows):
            self._rows = model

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
        self._refresh_after_choice()

    def action_toggle_row(self) -> None:
        """Enter/Space: toggle the current row, or apply when on Submit.

        Named ``toggle_row`` rather than ``toggle``: DOMNode already defines an
        ``action_toggle(attribute_name)`` and overriding it breaks its contract.
        """
        if self._editing_goal:
            return
        row = self._current_row()
        if row is None:
            return
        if row.kind == "submit":
            self.action_apply()
            return
        if row.kind == "context-file":
            self._save_context_md = not self._save_context_md
            self._render_rows()
            return
        if row.kind == "rec":
            self._toggle_rec(row.rec)
            self._refresh_after_choice()
            return
        if row.idea is not None:
            current = self._idea_kept.get(row.idea.id, row.idea.keep)
            self._idea_kept[row.idea.id] = not current
            self._rerender_headings()
            self._refresh_after_choice()
            return
        if row.item is not None:
            current_action = self._actions.get(row.item.id, "summarize")
            restored = (
                TriageProposal.defaults(self._breakdown).actions.get(
                    row.item.id, "summarize"
                )
                if current_action == "purge"
                else "purge"
            )
            self._actions[row.item.id] = restored
            self._refresh_after_choice()

    def action_set_keep(self) -> None:
        self._set_action("verbatim")

    def action_set_summarize(self) -> None:
        self._set_action("summarize")

    def action_set_drop(self) -> None:
        self._set_action("purge")

    def action_toggle_context_file(self) -> None:
        # 'c' is a letter: while the goal editor is open it belongs to the text.
        if self._editing_goal:
            return
        self._save_context_md = not self._save_context_md
        self._render_rows()

    # ---- goal editing ------------------------------------------------

    def action_edit_goal(self) -> None:
        if self._goal_input is None or self._editing_goal:
            return
        self._goal_input.value = self._goal
        self._goal_input.display = True
        self._goal_input.focus()

    def _close_goal_editor(self) -> None:
        if self._goal_input is None:
            return
        self._goal_input.display = False
        self.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        if value:
            self._goal = value
            self._goal_edited = True
        self._close_goal_editor()
        self._render_status()

    def action_apply(self) -> None:
        if self._editing_goal:
            return
        self.post_message(
            self.Apply(
                dict(self._actions),
                self.kept_ideas(),
                self._goal,
                self._save_context_md,
            )
        )

    def action_cancel(self) -> None:
        if self._editing_goal:
            self._close_goal_editor()
            return
        self.post_message(self.Cancel())

    def on_key(self, event: events.Key) -> None:
        if self._editing_goal:
            return
        self._handle_vim_navigation_key(event)
