"""Compaction driven by context-triage choices."""

from __future__ import annotations

from typing import cast

import pytest

from tests.conftest import build_test_vibe_config, make_test_models
from tests.mock.utils import mock_llm_chunk
from vibe.core.compaction import CompactionManager
from vibe.core.compaction.context import parse_previous_user_messages
from vibe.core.context_inspector.apply import PURGED_PLACEHOLDER
from vibe.core.context_inspector.breakdown import message_key
from vibe.core.telemetry.send import TelemetryClient
from vibe.core.types import (
    AgentStats,
    FunctionCall,
    LLMChunk,
    LLMMessage,
    MessageList,
    Role,
    ToolCall,
)


class _FakeComplete:
    def __init__(self, results: list[LLMChunk]) -> None:
        self._results = list(results)
        self.calls: list[dict] = []

    async def __call__(self, *, model, messages, tools, tool_choice, call_type):
        self.calls.append({"messages": list(messages)})
        return self._results.pop(0)


class _FakeTelemetry:
    def send_compaction_failed(
        self, *, reason, session_id=None, parent_session_id=None
    ):
        return None


async def _noop() -> None:
    return None


def _conversation() -> MessageList:
    return MessageList([
        LLMMessage(role=Role.system, content="sys"),
        LLMMessage(role=Role.user, content="the original plan"),
        LLMMessage(
            role=Role.assistant,
            content="searching",
            tool_calls=[
                ToolCall(
                    id="c1", index=0, function=FunctionCall(name="grep", arguments="{}")
                )
            ],
        ),
        LLMMessage(
            role=Role.tool,
            content="ENORMOUS TOOL OUTPUT",
            tool_call_id="c1",
            name="grep",
        ),
        LLMMessage(role=Role.user, content="carry on"),
    ])


def _keys(messages, *indices) -> frozenset[str]:
    return frozenset(message_key(i, messages[i]) for i in indices)


def _build_manager(
    messages: MessageList, stats: AgentStats
) -> tuple[CompactionManager, _FakeComplete]:
    complete = _FakeComplete([mock_llm_chunk(content="<summary>done</summary>")])
    manager = CompactionManager(
        messages=messages,
        stats_getter=lambda: stats,
        config_getter=lambda: build_test_vibe_config(
            models=make_test_models(auto_compact_threshold=999)
        ),
        complete=complete,
        available_tools=lambda: [],
        tool_choice=lambda: "auto",
        save=_noop,
        reset_session=_noop,
        telemetry_client=cast(TelemetryClient, _FakeTelemetry()),
        session_ids=lambda: ("sid", None),
    )
    return manager, complete


@pytest.mark.asyncio
async def test_defaults_match_untriaged_compaction() -> None:
    """Regression guard: the new parameters must not change existing behaviour."""
    plain_messages, triaged_messages = _conversation(), _conversation()

    plain, _ = _build_manager(plain_messages, AgentStats())
    await plain.compact()

    triaged, _ = _build_manager(triaged_messages, AgentStats())
    await triaged.compact(purge_keys=frozenset(), preserve_messages=())

    assert plain_messages[1].content == triaged_messages[1].content


@pytest.mark.asyncio
async def test_purged_messages_never_reach_the_summarizer() -> None:
    messages = _conversation()
    manager, complete = _build_manager(messages, AgentStats())

    await manager.compact(purge_keys=_keys(messages, 3))

    sent = complete.calls[0]["messages"]
    contents = [m.content or "" for m in sent]
    assert not any("ENORMOUS TOOL OUTPUT" in c for c in contents)
    assert any(PURGED_PLACEHOLDER in c for c in contents)


@pytest.mark.asyncio
async def test_purging_a_tool_result_keeps_the_call_pairing_intact() -> None:
    messages = _conversation()
    manager, complete = _build_manager(messages, AgentStats())

    await manager.compact(purge_keys=_keys(messages, 3))

    sent = complete.calls[0]["messages"]
    call_ids = {c.id for m in sent for c in (m.tool_calls or [])}
    result_ids = {m.tool_call_id for m in sent if m.role == Role.tool}
    assert call_ids == result_ids


@pytest.mark.asyncio
async def test_preserved_material_lands_in_the_envelope_verbatim() -> None:
    messages = _conversation()
    manager, _ = _build_manager(messages, AgentStats())
    kept = LLMMessage(role=Role.user, content="EXACT TEXT THAT MUST SURVIVE")

    await manager.compact(preserve_messages=(kept,))

    envelope = messages[1].content or ""
    assert "EXACT TEXT THAT MUST SURVIVE" in envelope
    assert "<preserved_context>" in envelope


@pytest.mark.asyncio
async def test_purging_a_user_message_removes_it_from_preserved_turns() -> None:
    messages = _conversation()
    manager, _ = _build_manager(messages, AgentStats())

    await manager.compact(purge_keys=_keys(messages, 1))

    preserved = parse_previous_user_messages(messages[1].content or "")
    assert "the original plan" not in preserved
    assert "carry on" in preserved


@pytest.mark.asyncio
async def test_system_prompt_survives_triage() -> None:
    messages = _conversation()
    manager, _ = _build_manager(messages, AgentStats())

    await manager.compact(purge_keys=_keys(messages, 1, 2, 3))

    assert messages[0].role == Role.system
    assert messages[0].content == "sys"
