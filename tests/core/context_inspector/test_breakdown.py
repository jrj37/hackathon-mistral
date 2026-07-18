from __future__ import annotations

import json

from vibe.core.context_inspector.breakdown import build_breakdown, message_tokens
from vibe.core.types import FunctionCall, LLMMessage, Role, ToolCall


def _tool_call(call_id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(
        id=call_id, function=FunctionCall(name=name, arguments=json.dumps(arguments))
    )


def _conversation() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="system prompt"),
        LLMMessage(role=Role.user, content="build the thing"),
        LLMMessage(
            role=Role.assistant,
            content="reading files",
            tool_calls=[
                _tool_call("c1", "read_file", path="vibe/core/a.py"),
                _tool_call("c2", "read_file", path="vibe/core/b.py"),
            ],
        ),
        LLMMessage(
            role=Role.tool, content="a" * 400, tool_call_id="c1", name="read_file"
        ),
        LLMMessage(
            role=Role.tool, content="b" * 400, tool_call_id="c2", name="read_file"
        ),
        LLMMessage(
            role=Role.assistant,
            content="running tests",
            tool_calls=[_tool_call("c3", "bash", command="pytest tests/")],
        ),
        LLMMessage(role=Role.tool, content="ok", tool_call_id="c3", name="bash"),
    ]


def test_empty_conversation_yields_empty_breakdown():
    breakdown = build_breakdown([])
    assert breakdown.items == ()
    assert breakdown.total_tokens == 0


def test_system_prompt_is_not_triageable():
    breakdown = build_breakdown(_conversation())
    kinds = {item.kind for item in breakdown.items}
    assert "system_prompt" in kinds
    assert all(item.kind != "system_prompt" for item in breakdown.triageable_items)


def test_tool_results_group_by_tool_and_target_directory():
    breakdown = build_breakdown(_conversation())
    tool_items = [i for i in breakdown.items if i.kind == "tool_result"]

    labels = [item.label for item in tool_items]
    assert "read_file × 2 — vibe/core/" in labels
    assert "bash — pytest" in labels


def test_grouped_item_covers_every_underlying_message():
    breakdown = build_breakdown(_conversation())
    read_group = next(i for i in breakdown.items if i.label.startswith("read_file"))
    assert read_group.message_indices == (3, 4)
    assert read_group.message_count == 2


def test_total_tokens_match_sum_of_items():
    breakdown = build_breakdown(_conversation())
    assert breakdown.total_tokens == sum(i.tokens for i in breakdown.items)


def test_tool_call_arguments_count_toward_the_calling_message():
    message = LLMMessage(
        role=Role.assistant,
        content="hi",
        tool_calls=[_tool_call("c1", "read_file", path="x" * 100)],
    )
    assert message_tokens(message) > message_tokens(
        LLMMessage(role=Role.assistant, content="hi")
    )


def test_tool_result_without_matching_call_still_grouped():
    messages = [
        LLMMessage(role=Role.system, content="s"),
        LLMMessage(
            role=Role.tool, content="orphan", tool_call_id="missing", name="grep"
        ),
    ]
    breakdown = build_breakdown(messages)
    tool_items = [i for i in breakdown.items if i.kind == "tool_result"]
    assert len(tool_items) == 1
    assert tool_items[0].label == "grep"


def test_malformed_tool_arguments_do_not_raise():
    messages = [
        LLMMessage(role=Role.system, content="s"),
        LLMMessage(
            role=Role.assistant,
            content="x",
            tool_calls=[
                ToolCall(
                    id="c1", function=FunctionCall(name="read_file", arguments="{{")
                )
            ],
        ),
        LLMMessage(role=Role.tool, content="r", tool_call_id="c1", name="read_file"),
    ]
    breakdown = build_breakdown(messages)
    assert any(i.kind == "tool_result" for i in breakdown.items)


def test_injected_user_message_labelled_separately():
    messages = [
        LLMMessage(role=Role.system, content="s"),
        LLMMessage(role=Role.user, content="real turn"),
        LLMMessage(role=Role.user, content="injected", injected=True),
    ]
    breakdown = build_breakdown(messages)
    labels = [i.label for i in breakdown.items if i.kind == "user_message"]
    assert "Your message" in labels
    assert "Injected context" in labels


def test_compaction_summary_detected():
    messages = [
        LLMMessage(role=Role.system, content="s"),
        LLMMessage(
            role=Role.user,
            content="<compaction_summary>prior</compaction_summary>",
            injected=True,
        ),
    ]
    breakdown = build_breakdown(messages)
    assert any(i.kind == "compaction_summary" for i in breakdown.items)


def test_items_are_ordered_by_position_in_conversation():
    breakdown = build_breakdown(_conversation())
    firsts = [item.message_indices[0] for item in breakdown.items]
    assert firsts == sorted(firsts)
