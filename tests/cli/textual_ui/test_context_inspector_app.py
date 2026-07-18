from __future__ import annotations

import json

import pytest
from textual.app import App, ComposeResult

from vibe.cli.textual_ui.widgets.context_inspector_app import ContextInspectorApp
from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import Idea, TriageProposal
from vibe.core.types import FunctionCall, LLMMessage, Role, ToolCall


def _messages() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="system prompt"),
        LLMMessage(role=Role.user, content="the plan that must survive"),
        LLMMessage(
            role=Role.assistant,
            content="searching",
            tool_calls=[
                ToolCall(
                    id="c1",
                    function=FunctionCall(
                        name="grep", arguments=json.dumps({"pattern": "x"})
                    ),
                )
            ],
        ),
        LLMMessage(
            role=Role.tool, content="bulk " * 500, tool_call_id="c1", name="grep"
        ),
    ]


class _Harness(App):
    def __init__(self) -> None:
        super().__init__()
        self.messages = _messages()
        self.breakdown = build_breakdown(self.messages)
        self.inspector = ContextInspectorApp(
            self.breakdown, self.messages, context_limit=200_000
        )
        self.applied: dict[str, str] | None = None
        self.applied_ideas: tuple = ()
        self.applied_goal: str | None = None
        self.applied_save_context: bool | None = None

    def compose(self) -> ComposeResult:
        yield self.inspector

    def on_context_inspector_app_apply(self, message: ContextInspectorApp.Apply):
        self.applied = message.actions
        self.applied_ideas = message.kept_ideas
        self.applied_goal = message.goal
        self.applied_save_context = message.save_context_md


def _rendered_rows(app: _Harness) -> list[str]:
    return [str(r.render()) for r in app.inspector.query(".context-inspector-row")]


async def _press_submit(pilot, app: _Harness) -> None:
    """Walk the cursor to the Submit row and activate it."""
    for _ in range(2 * len(app.inspector._rows)):
        if app.inspector._rows[app.inspector._selected].kind == "submit":
            break
        await pilot.press("down")
    await pilot.press("enter")
    await pilot.pause()


@pytest.mark.asyncio
async def test_inspector_shows_no_per_kind_token_breakdown():
    """The status bar already reports usage; the panel stays uncluttered."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.inspector.query(".context-inspector-summary")

        rendered = " ".join(_rendered_rows(app))
        for noise in ("System prompt:", "Your messages:", "Assistant replies:"):
            assert noise not in rendered


@pytest.mark.asyncio
async def test_every_tool_item_gets_a_customization_row():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        item_rows = [r for r in app.inspector._rows if r.kind == "item"]
        tools = [i for i in app.breakdown.triageable_items if i.kind == "tool_result"]
        assert len(item_rows) == len(tools)


@pytest.mark.asyncio
async def test_customization_offers_tools_but_not_raw_messages():
    """Messages stay out: triaging the thread line by line invites self-harm."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        rendered = _rendered_rows(app)
        assert any("Customization" in r for r in rendered)
        assert any("Tools" in r for r in rendered)
        assert not any("Messages" in r for r in rendered)


@pytest.mark.asyncio
async def test_keys_change_the_action_and_mark_the_row():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )

        # Move to the bulky tool result and drop it.
        for _ in range(len(app.inspector._rows)):
            row = str(
                app.inspector
                .query(".context-inspector-row")
                .nodes[app.inspector._selected]
                .render()
            )
            if "grep" in row:
                break
            await pilot.press("down")
        await pilot.press("d")
        await pilot.pause()

        assert app.inspector._actions[tool_item.id] == "purge"
        marked = str(
            app.inspector
            .query(".context-inspector-row")
            .nodes[app.inspector._selected]
            .render()
        )
        assert "[x]" in marked


@pytest.mark.asyncio
async def test_space_marks_an_item_for_removal_and_back():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        # First selectable row is the grep tool row (Files/Ideas groups empty).
        assert app.inspector._rows[app.inspector._selected].item is not None

        await pilot.press("space")
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "purge"

        await pilot.press("space")
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "summarize"


@pytest.mark.asyncio
async def test_submit_row_emits_the_chosen_actions():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _press_submit(pilot, app)
        assert app.applied is not None
        assert set(app.applied) >= {i.id for i in app.breakdown.triageable_items}


@pytest.mark.asyncio
async def test_enter_selects_instead_of_applying():
    """Enter on a triage row toggles it — only the Submit row applies."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        assert app.inspector._rows[app.inspector._selected].item is not None

        await pilot.press("enter")
        await pilot.pause()

        assert app.applied is None
        assert app.inspector._actions[tool_item.id] == "purge"


@pytest.mark.asyncio
async def test_screen_is_usable_before_any_proposal_arrives():
    """The inspector must never block on the advisory model call."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "what is your goal" in status
        await pilot.press("d")  # still interactive
        await pilot.pause()


@pytest.mark.asyncio
async def test_failed_proposal_is_reported_without_losing_the_screen():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(
            TriageProposal.defaults(app.breakdown, failed=True)
        )
        await pilot.pause()
        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "unavailable" in status
        assert len(app.inspector.query(".context-inspector-row")) > 0


@pytest.mark.asyncio
async def test_failed_proposal_with_heuristics_still_shows_suggestions():
    """The offline fallback must render like a real proposal, plus a notice."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        app.inspector.apply_proposal(
            TriageProposal(
                actions={tool_item.id: "purge"},
                reasons={tool_item.id: "duplicate calls"},
                ideas=(
                    Idea(id="idea-0", title="You asked: fix the bug", detail="fix"),
                ),
                failed=True,
                failure_reason="timed out after 45s",
            )
        )
        await pilot.pause()
        await pilot.pause()

        rendered = _rendered_rows(app)
        assert any("Recommendations from Vibe" in r for r in rendered)
        assert any("You asked: fix the bug" in r for r in rendered)
        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "unavailable" in status


@pytest.mark.asyncio
async def test_failure_reason_is_shown_so_the_state_is_diagnosable():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(
            TriageProposal.defaults(
                app.breakdown, failed=True, failure_reason="timed out after 45s"
            )
        )
        await pilot.pause()

        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "timed out after 45s" in status


@pytest.mark.asyncio
async def test_proposal_reasons_are_displayed():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        app.inspector.apply_proposal(
            TriageProposal(
                actions={tool_item.id: "purge"},
                reasons={tool_item.id: "superseded search"},
            )
        )
        await pilot.pause()
        assert any("superseded search" in r for r in _rendered_rows(app))


# ---- goal ----------------------------------------------------------


@pytest.mark.asyncio
async def test_proposed_goal_is_asked_back_as_a_question():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(
            TriageProposal(actions={}, reasons={}, goal="plan the weekend")
        )
        await pilot.pause()

        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "is your goal" in status
        assert "plan the weekend" in status


@pytest.mark.asyncio
async def test_g_opens_the_editor_and_the_typed_goal_sticks():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("g")
        await pilot.pause()
        assert app.inspector._editing_goal

        for char in "hi":
            await pilot.press(char)
        await pilot.press("enter")
        await pilot.pause()

        assert not app.inspector._editing_goal
        assert app.inspector._goal == "hi"
        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert '"hi"' in status


@pytest.mark.asyncio
async def test_escape_while_editing_closes_the_editor_not_the_inspector():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("g")
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause()

        assert not app.inspector._editing_goal
        assert app.applied is None  # inspector still open, nothing emitted


@pytest.mark.asyncio
async def test_apply_carries_the_goal():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("g")
        await pilot.pause()
        for char in "ship it":
            await pilot.press("space" if char == " " else char)
        await pilot.press("enter")
        await pilot.pause()

        await _press_submit(pilot, app)

        assert app.applied_goal == "ship it"


@pytest.mark.asyncio
async def test_user_edited_goal_survives_a_late_proposal():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("g")
        await pilot.pause()
        for char in "mine":
            await pilot.press(char)
        await pilot.press("enter")
        await pilot.pause()

        app.inspector.apply_proposal(
            TriageProposal(actions={}, reasons={}, goal="the model's guess")
        )
        await pilot.pause()

        assert app.inspector._goal == "mine"


# ---- recommendations -----------------------------------------------


def _proposal_with_recommendations(app: _Harness) -> TriageProposal:
    tool_item = next(
        i for i in app.breakdown.triageable_items if i.kind == "tool_result"
    )
    assistant = next(i for i in app.breakdown.triageable_items if i.kind == "assistant")
    user = next(i for i in app.breakdown.triageable_items if i.kind == "user_message")
    return TriageProposal(
        actions={tool_item.id: "purge", assistant.id: "summarize", user.id: "verbatim"},
        reasons={tool_item.id: "duplicate read"},
        goal="find the needle",
    )


@pytest.mark.asyncio
async def test_recommendations_appear_with_their_token_savings():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(_proposal_with_recommendations(app))
        await pilot.pause()
        await pilot.pause()

        rendered = _rendered_rows(app)
        assert any("Recommendations from Vibe" in r for r in rendered)
        assert any("Summarize" in r and "tokens" in r for r in rendered)
        assert any("Remove" in r and "duplicate" in r for r in rendered)


@pytest.mark.asyncio
async def test_toggling_the_remove_recommendation_demotes_to_summarize():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(_proposal_with_recommendations(app))
        await pilot.pause()
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        assert app.inspector._actions[tool_item.id] == "purge"

        # First selectable row is the Summarize recommendation; next is Remove.
        await pilot.press("down")
        await pilot.press("space")
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "summarize"

        await pilot.press("space")
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "purge"


@pytest.mark.asyncio
async def test_declining_the_summarize_recommendation_keeps_verbatim():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        app.inspector.apply_proposal(_proposal_with_recommendations(app))
        await pilot.pause()
        await pilot.pause()
        assistant = next(
            i for i in app.breakdown.triageable_items if i.kind == "assistant"
        )

        await pilot.press("space")  # cursor starts on the Summarize bundle
        await pilot.pause()
        assert app.inspector._actions[assistant.id] == "verbatim"


@pytest.mark.asyncio
async def test_no_recommendations_before_the_proposal_arrives():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not any("Recommendations" in r for r in _rendered_rows(app))


# ---- ideas ---------------------------------------------------------


def _ideas(*keeps: bool) -> tuple[Idea, ...]:
    return tuple(
        Idea(
            id=f"idea-{n}",
            title=f"Improve feature {n}",
            detail=f"Detail for idea {n}.",
            keep=keep,
        )
        for n, keep in enumerate(keeps)
    )


async def _with_ideas(pilot, app, *keeps: bool):
    app.inspector.apply_proposal(
        TriageProposal(actions={}, reasons={}, ideas=_ideas(*keeps))
    )
    await pilot.pause()
    await pilot.pause()


@pytest.mark.asyncio
async def test_ideas_group_appears_inside_customization():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True, False)

        rendered = _rendered_rows(app)
        assert any("Ideas (2/3 kept" in r for r in rendered)
        assert any("Improve feature 0" in r for r in rendered)


@pytest.mark.asyncio
async def test_idea_checkboxes_mark_removal_not_keeping():
    """In the customization list, [x] means removed — for ideas too."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, False)

        rendered = _rendered_rows(app)
        assert any("[ ]" in r and "Improve feature 0" in r for r in rendered)
        assert any("[x]" in r and "Improve feature 1" in r for r in rendered)


@pytest.mark.asyncio
async def test_space_toggles_the_highlighted_idea():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True)
        before = len(app.inspector.kept_ideas())

        # The cursor starts on the Summarize bundle; walk down to the first idea.
        while app.inspector._rows[app.inspector._selected].idea is None:
            await pilot.press("down")
        await pilot.press("space")
        await pilot.pause()

        assert len(app.inspector.kept_ideas()) == before - 1


@pytest.mark.asyncio
async def test_headings_are_skipped_when_navigating():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True)

        for _ in range(12):
            await pilot.press("down")
            await pilot.pause()
            row = app.inspector._rows[app.inspector._selected]
            assert row.selectable, "cursor landed on a heading"


@pytest.mark.asyncio
async def test_apply_carries_only_the_kept_ideas():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, False, True)

        await _press_submit(pilot, app)

        titles = [i.title for i in app.applied_ideas]
        assert titles == ["Improve feature 0", "Improve feature 2"]


@pytest.mark.asyncio
async def test_before_line_opens_the_screen_with_the_current_cost():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        before = str(app.inspector.query_one(".context-inspector-before").render())
        assert before.startswith("BEFORE:")
        assert "tokens" in before


@pytest.mark.asyncio
async def test_after_line_closes_the_screen_with_the_projection():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        projection = str(
            app.inspector.query_one(".context-inspector-projection").render()
        )
        assert projection.startswith("After compaction:")
        assert "tokens" in projection


@pytest.mark.asyncio
async def test_clicking_the_submit_row_applies_the_selection():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click(".context-inspector-submit-row")
        await pilot.pause()

        assert app.applied is not None
        assert app.applied_save_context is False


@pytest.mark.asyncio
async def test_enter_on_context_md_row_then_submit_carries_the_save():
    """The whole flow is arrows + Enter: toggle CONTEXT.md, then Submit."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        for _ in range(2 * len(app.inspector._rows)):
            if app.inspector._rows[app.inspector._selected].kind == "context-file":
                break
            await pilot.press("down")

        await pilot.press("enter")
        await pilot.pause()
        assert app.applied is None  # toggled, not applied

        await _press_submit(pilot, app)
        assert app.applied is not None
        assert app.applied_save_context is True


@pytest.mark.asyncio
async def test_clicking_a_row_toggles_its_removal():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        tool_item = next(
            i for i in app.breakdown.triageable_items if i.kind == "tool_result"
        )
        index = next(
            i
            for i, row in enumerate(app.inspector._rows)
            if row.item is not None and row.item.id == tool_item.id
        )

        app.inspector._click_row(index)
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "purge"

        app.inspector._click_row(index)
        await pilot.pause()
        assert app.inspector._actions[tool_item.id] == "summarize"


@pytest.mark.asyncio
async def test_clicking_the_footer_toggles_the_context_md_choice():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click(".context-inspector-footer")
        await pilot.pause()
        assert "[x]" in str(
            app.inspector.query_one(".context-inspector-footer").render()
        )


@pytest.mark.asyncio
async def test_projection_promises_reversibility():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        projection = str(
            app.inspector.query_one(".context-inspector-projection").render()
        )
        assert "context undo" in projection


@pytest.mark.asyncio
async def test_footer_offers_to_persist_the_context():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        footer = str(app.inspector.query_one(".context-inspector-footer").render())
        assert "CONTEXT.md" in footer


@pytest.mark.asyncio
async def test_saving_to_context_md_is_off_until_asked_for():
    """It is offered as optional, so it must never happen by default."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        footer = str(app.inspector.query_one(".context-inspector-footer").render())
        assert "[ ]" in footer

        await _press_submit(pilot, app)
        assert app.applied_save_context is False


@pytest.mark.asyncio
async def test_c_toggles_the_context_file_choice_and_apply_carries_it():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert "[x]" in str(
            app.inspector.query_one(".context-inspector-footer").render()
        )

        await pilot.press("c")
        await pilot.pause()
        assert "[ ]" in str(
            app.inspector.query_one(".context-inspector-footer").render()
        )

        await pilot.press("c")
        await _press_submit(pilot, app)
        assert app.applied_save_context is True


@pytest.mark.asyncio
async def test_c_does_not_toggle_while_the_goal_is_being_typed():
    """'c' is a letter: it must reach the goal editor, not the checkbox."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("g")
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()

        assert "[ ]" in str(
            app.inspector.query_one(".context-inspector-footer").render()
        )
        assert app.inspector._goal_input is not None
        assert "c" in app.inspector._goal_input.value
