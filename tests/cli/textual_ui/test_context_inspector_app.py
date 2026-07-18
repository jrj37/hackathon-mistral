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

    def compose(self) -> ComposeResult:
        yield self.inspector

    def on_context_inspector_app_apply(self, message: ContextInspectorApp.Apply):
        self.applied = message.actions
        self.applied_ideas = message.kept_ideas


@pytest.mark.asyncio
async def test_inspector_shows_no_per_kind_token_breakdown():
    """The status bar already reports usage; the panel stays uncluttered."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.inspector.query(".context-inspector-summary")

        rendered = " ".join(
            str(r.render()) for r in app.inspector.query(".context-inspector-row")
        )
        for noise in ("System prompt:", "Your messages:", "Assistant replies:"):
            assert noise not in rendered


@pytest.mark.asyncio
async def test_rows_exist_for_every_triageable_item():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        rows = app.inspector.query(".context-inspector-row")
        assert len(rows) == len(app.breakdown.triageable_items)


@pytest.mark.asyncio
async def test_keys_change_the_action_and_update_the_projection():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        before = str(app.inspector.query_one(".context-inspector-footer").render())

        # Move to the bulky tool result and drop it.
        for _ in range(len(app.breakdown.triageable_items)):
            await pilot.press("down")
            row = str(
                app.inspector
                .query(".context-inspector-row")
                .nodes[app.inspector._selected]
                .render()
            )
            if "grep" in row:
                break
        await pilot.press("d")
        await pilot.pause()

        after = str(app.inspector.query_one(".context-inspector-footer").render())
        assert "dropped" in after
        assert before != after


@pytest.mark.asyncio
async def test_enter_emits_the_chosen_actions():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app.applied is not None
        assert set(app.applied) >= {i.id for i in app.breakdown.triageable_items}


@pytest.mark.asyncio
async def test_screen_is_usable_before_any_proposal_arrives():
    """The inspector must never block on the advisory model call."""
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "Asking Mistral" in status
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
        rows = [str(r.render()) for r in app.inspector.query(".context-inspector-row")]
        assert any("superseded search" in r for r in rows)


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
async def test_ideas_section_appears_when_the_proposal_carries_ideas():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True, False)

        rows = [str(r.render()) for r in app.inspector.query(".context-inspector-row")]
        assert any("Ideas to carry forward (3 found)" in r for r in rows)
        assert any("Where the tokens are" in r for r in rows)
        assert any("Improve feature 0" in r for r in rows)


@pytest.mark.asyncio
async def test_idea_checkboxes_reflect_the_proposed_selection():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, False)

        rows = [str(r.render()) for r in app.inspector.query(".context-inspector-row")]
        assert any("[x]" in r and "Improve feature 0" in r for r in rows)
        assert any("[ ]" in r and "Improve feature 1" in r for r in rows)


@pytest.mark.asyncio
async def test_multiple_ideas_can_be_kept_at_once():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, False, False, False)

        await pilot.press("a")  # select all
        await pilot.pause()

        assert len(app.inspector.kept_ideas()) == 3


@pytest.mark.asyncio
async def test_space_toggles_the_highlighted_idea():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True)
        before = len(app.inspector.kept_ideas())

        await pilot.press("space")
        await pilot.pause()

        assert len(app.inspector.kept_ideas()) == before - 1


@pytest.mark.asyncio
async def test_n_deselects_every_idea():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, True)

        await pilot.press("n")
        await pilot.pause()

        assert app.inspector.kept_ideas() == ()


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

        await pilot.press("enter")
        await pilot.pause()

        titles = [i.title for i in app.applied_ideas]
        assert titles == ["Improve feature 0", "Improve feature 2"]


@pytest.mark.asyncio
async def test_status_reports_how_many_ideas_are_kept():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        await _with_ideas(pilot, app, True, False, True)

        status = str(app.inspector.query_one(".context-inspector-status").render())
        assert "2/3 ideas kept" in status
