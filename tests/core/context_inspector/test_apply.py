from __future__ import annotations

import json

from vibe.core.context_inspector.apply import (
    PURGED_PLACEHOLDER,
    apply_purge,
    build_plan,
)
from vibe.core.context_inspector.breakdown import build_breakdown, message_key
from vibe.core.types import FunctionCall, LLMMessage, Role, ToolCall


def _messages() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(role=Role.user, content="keep this plan exactly"),
        LLMMessage(
            role=Role.assistant,
            content="looking",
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
            role=Role.tool, content="bulk output", tool_call_id="c1", name="grep"
        ),
    ]


def _keys(messages, *indices) -> frozenset[str]:
    return frozenset(message_key(i, messages[i]) for i in indices)


def _item(breakdown, kind):
    return next(i for i in breakdown.items if i.kind == kind)


def test_purged_tool_result_keeps_its_slot_with_a_placeholder():
    messages = _messages()
    purged = apply_purge(messages, _keys(messages, 3))

    assert len(purged) == len(messages)
    assert purged[3].content == PURGED_PLACEHOLDER
    assert purged[3].tool_call_id == "c1"


def test_purged_assistant_with_tool_calls_keeps_its_calls():
    messages = _messages()
    purged = apply_purge(messages, _keys(messages, 2))

    assert purged[2].tool_calls is not None
    assert purged[2].tool_calls[0].id == "c1"
    assert purged[2].content == PURGED_PLACEHOLDER


def test_purged_plain_message_is_dropped_entirely():
    messages = _messages()
    purged = apply_purge(messages, _keys(messages, 1))

    assert len(purged) == len(messages) - 1
    assert all("keep this plan" not in (m.content or "") for m in purged)


def test_no_purge_keys_returns_an_equivalent_list():
    messages = _messages()
    assert apply_purge(messages, frozenset()) == messages


def test_purge_survives_messages_being_inserted_before_the_target():
    """Regression: compact() inserts synthetic tool replies before purging.

    Positions captured while the inspector was open would then address the
    wrong message, so the plan must travel by stable key instead.
    """
    messages = _messages()
    keys = _keys(messages, 3)  # the bulky grep result

    shifted = [
        messages[0],
        LLMMessage(role=Role.user, content="inserted after the user decided"),
        *messages[1:],
    ]
    purged = apply_purge(shifted, keys)

    assert all("bulk output" not in (m.content or "") for m in purged)
    assert any("inserted after the user decided" in (m.content or "") for m in purged)


def test_verbatim_tool_result_is_preserved_byte_for_byte():
    messages = _messages()
    breakdown = build_breakdown(messages)
    tool_item = _item(breakdown, "tool_result")

    plan = build_plan(breakdown, {tool_item.id: "verbatim"}, messages)

    assert len(plan.preserve_messages) == 1
    assert "bulk output" in (plan.preserve_messages[0].content or "")


def test_verbatim_user_message_is_left_to_the_existing_path():
    messages = _messages()
    breakdown = build_breakdown(messages)
    user_item = _item(breakdown, "user_message")

    plan = build_plan(breakdown, {user_item.id: "verbatim"}, messages)

    # collect_prior_user_messages already preserves it; re-adding would duplicate.
    assert plan.preserve_messages == ()
    assert plan.preserved_tokens > 0


def test_purge_action_collects_every_message_of_the_group():
    messages = _messages()
    breakdown = build_breakdown(messages)
    tool_item = _item(breakdown, "tool_result")

    plan = build_plan(breakdown, {tool_item.id: "purge"}, messages)

    assert plan.purge_keys == frozenset(tool_item.message_keys)
    assert plan.purged_tokens == tool_item.tokens


def test_unspecified_items_fall_back_to_their_default_action():
    messages = _messages()
    breakdown = build_breakdown(messages)

    plan = build_plan(breakdown, {}, messages)

    assert plan.purge_keys == frozenset()
    assert plan.preserve_messages == ()


def test_plan_reports_no_changes_when_nothing_is_purged_or_kept():
    messages = _messages()
    breakdown = build_breakdown(messages)
    actions = {i.id: "summarize" for i in breakdown.triageable_items}

    assert build_plan(breakdown, actions, messages).has_changes is False
