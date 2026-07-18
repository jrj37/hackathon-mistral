from __future__ import annotations

import json

import pytest

from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import (
    parse_triage_response,
    propose_triage,
    render_triage_request,
)
from vibe.core.types import LLMChunk, LLMMessage, Role


def _messages() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(role=Role.user, content="the plan"),
        LLMMessage(
            role=Role.tool, content="bulk" * 100, tool_call_id="c1", name="grep"
        ),
    ]


def _breakdown():
    return build_breakdown(_messages())


def _response(**actions) -> str:
    return json.dumps({
        "items": [
            {"id": item_id, "action": action, "reason": "because"}
            for item_id, action in actions.items()
        ]
    })


def test_defaults_preserve_user_and_summarize_the_rest():
    breakdown = _breakdown()
    proposal = parse_triage_response("not json at all", breakdown)

    user_item = next(i for i in breakdown.items if i.kind == "user_message")
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")
    assert proposal.actions[user_item.id] == "verbatim"
    assert proposal.actions[tool_item.id] == "summarize"
    assert proposal.failed is True


def test_valid_response_is_applied():
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")
    proposal = parse_triage_response(_response(**{tool_item.id: "purge"}), breakdown)

    assert proposal.actions[tool_item.id] == "purge"
    assert proposal.reasons[tool_item.id] == "because"
    assert proposal.failed is False


def test_json_embedded_in_prose_is_recovered():
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")
    text = f"Here you go:\n{_response(**{tool_item.id: 'purge'})}\nHope that helps!"

    assert parse_triage_response(text, breakdown).actions[tool_item.id] == "purge"


def test_unknown_item_id_is_ignored():
    breakdown = _breakdown()
    proposal = parse_triage_response(_response(**{"msg-999": "purge"}), breakdown)
    assert "msg-999" not in proposal.actions


def test_unknown_action_falls_back_to_default_for_that_item():
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")
    proposal = parse_triage_response(_response(**{tool_item.id: "yeet"}), breakdown)
    assert proposal.actions[tool_item.id] == "summarize"


def test_one_bad_entry_does_not_discard_the_good_ones():
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")
    payload = json.dumps({
        "items": ["this is not an object", {"id": tool_item.id, "action": "purge"}]
    })
    assert parse_triage_response(payload, breakdown).actions[tool_item.id] == "purge"


def test_request_lists_every_triageable_item():
    breakdown = _breakdown()
    request = render_triage_request(breakdown)
    for item in breakdown.triageable_items:
        assert f"id={item.id}" in request


@pytest.mark.asyncio
async def test_propose_triage_degrades_when_the_call_fails():
    breakdown = _breakdown()

    async def failing(**_kwargs):
        raise RuntimeError("model unavailable")

    proposal = await propose_triage(breakdown, complete=failing, model=object())

    assert proposal.failed is True
    user_item = next(i for i in breakdown.items if i.kind == "user_message")
    assert proposal.actions[user_item.id] == "verbatim"


@pytest.mark.asyncio
async def test_propose_triage_returns_parsed_actions():
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.items if i.kind == "tool_result")

    async def responding(**_kwargs):
        return LLMChunk(
            message=LLMMessage(
                role=Role.assistant, content=_response(**{tool_item.id: "purge"})
            )
        )

    proposal = await propose_triage(breakdown, complete=responding, model=object())
    assert proposal.actions[tool_item.id] == "purge"
