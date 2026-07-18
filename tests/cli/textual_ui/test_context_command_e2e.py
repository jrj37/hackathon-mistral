"""End-to-end: typing /context in the real app opens the inspector and compacts."""

from __future__ import annotations

import json

import pytest

from tests.conftest import build_test_vibe_app
from vibe.cli.textual_ui.widgets.chat_input import ChatTextArea
from vibe.cli.textual_ui.widgets.context_inspector_app import ContextInspectorApp
from vibe.core.context_inspector.triage import TriageProposal
from vibe.core.types import FunctionCall, LLMMessage, Role, ToolCall


def _seed_conversation(app) -> None:
    app.agent_loop.messages.reset([
        LLMMessage(role=Role.system, content="system prompt"),
        LLMMessage(role=Role.user, content="the plan that must survive"),
        LLMMessage(
            role=Role.assistant,
            content="searching",
            tool_calls=[
                ToolCall(
                    id="c1",
                    function=FunctionCall(
                        name="grep",
                        arguments=json.dumps({
                            "pattern": "needle",
                            "path": "vibe/x.py",
                        }),
                    ),
                )
            ],
        ),
        LLMMessage(
            role=Role.tool, content="bulk " * 800, tool_call_id="c1", name="grep"
        ),
    ])


async def _type_context_command(pilot, app) -> None:
    app.query_one(ChatTextArea).focus()
    await pilot.pause(0.1)
    for char in "/context":
        await pilot.press(char)
    await pilot.press("enter")
    await pilot.pause(0.2)


@pytest.mark.asyncio
async def test_context_command_opens_the_inspector() -> None:
    app = build_test_vibe_app()
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        _seed_conversation(app)

        await _type_context_command(pilot, app)

        inspector = app.query_one(ContextInspectorApp)
        rows = [str(r.render()) for r in inspector.query(".context-inspector-row")]
        assert rows, "inspector opened with no rows"
        assert any("grep" in row for row in rows)


@pytest.mark.asyncio
async def test_inspector_surfaces_the_bulky_tool_group() -> None:
    app = build_test_vibe_app()
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        _seed_conversation(app)
        await _type_context_command(pilot, app)

        inspector = app.query_one(ContextInspectorApp)
        rows = [str(r.render()) for r in inspector.query(".context-inspector-row")]
        assert any("grep" in row for row in rows)


@pytest.mark.asyncio
async def test_escape_closes_the_inspector_without_touching_history() -> None:
    app = build_test_vibe_app()
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        _seed_conversation(app)
        before = len(app.agent_loop.messages)
        await _type_context_command(pilot, app)

        await pilot.press("escape")
        await pilot.pause(0.2)

        assert not app.query(ContextInspectorApp)
        assert len(app.agent_loop.messages) == before


@pytest.mark.asyncio
async def test_applying_a_drop_purges_that_material_from_the_context() -> None:
    app = build_test_vibe_app()
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        _seed_conversation(app)
        await _type_context_command(pilot, app)

        inspector = app.query_one(ContextInspectorApp)
        breakdown = app.agent_loop.build_context_breakdown()
        tool_item = next(
            i for i in breakdown.triageable_items if i.kind == "tool_result"
        )
        inspector.apply_proposal(
            TriageProposal(
                actions={tool_item.id: "purge"}, reasons={tool_item.id: "bulk output"}
            )
        )
        await pilot.pause(0.1)

        await pilot.press("enter")
        await pilot.pause(0.5)

        # The compaction task runs against the real (mocked-backend) loop; what
        # matters here is that the bulky payload is gone from the live history.
        history = " ".join(m.content or "" for m in app.agent_loop.messages)
        assert "bulk bulk bulk" not in history


@pytest.mark.asyncio
async def test_screen_resolves_even_when_the_proposal_raises() -> None:
    """Regression: an exception in the detached task left the screen stuck.

    asyncio swallows exceptions from tasks nobody awaits, so the status stayed
    on 'Asking Mistral…' forever with no ideas and no way to know why.
    """
    app = build_test_vibe_app()
    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        _seed_conversation(app)

        async def boom(_breakdown):
            raise RuntimeError("backend exploded")

        app.agent_loop.propose_context_triage = boom

        await _type_context_command(pilot, app)
        for _ in range(6):
            await pilot.pause(0.1)

        inspector = app.query_one(ContextInspectorApp)
        status = str(inspector.query_one(".context-inspector-status").render())
        assert "Asking Mistral" not in status
        assert "unavailable" in status
