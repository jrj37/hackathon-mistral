from __future__ import annotations

import json

import pytest
from textual.app import App, ComposeResult

from vibe.cli.textual_ui.widgets.context_inspector_app import ContextInspectorApp
from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import TriageProposal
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

    def compose(self) -> ComposeResult:
        yield self.inspector

    def on_context_inspector_app_apply(self, message: ContextInspectorApp.Apply):
        self.applied = message.actions


@pytest.mark.asyncio
async def test_inspector_renders_the_breakdown():
    app = _Harness()
    async with app.run_test() as pilot:
        await pilot.pause()
        rendered = str(app.inspector.query_one(".context-inspector-summary").render())
        assert "Context:" in rendered
        assert "Tool results" in rendered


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
