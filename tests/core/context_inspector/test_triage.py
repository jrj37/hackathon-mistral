from __future__ import annotations

import asyncio
import json

import pytest

from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import (
    parse_triage_response,
    propose_triage,
    render_digest,
    render_triage_request,
)
from vibe.core.types import LLMChunk, LLMMessage, Role
from vibe.core.utils.tokens import approx_token_count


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


# ---- goal ----------------------------------------------------------


def test_goal_is_parsed_from_the_response():
    payload = json.dumps({"goal": "Plan the weekend: hotel, places, food", "items": []})
    proposal = parse_triage_response(payload, _breakdown())

    assert proposal.goal == "Plan the weekend: hotel, places, food"
    assert proposal.failed is False


def test_missing_goal_is_empty_not_a_failure():
    proposal = parse_triage_response(json.dumps({"items": []}), _breakdown())
    assert proposal.goal == ""
    assert proposal.failed is False


def test_goal_survives_a_broken_items_block():
    """The goal and the items parse independently, like ideas do."""
    payload = json.dumps({"goal": "ship the feature", "items": "not a list"})
    proposal = parse_triage_response(payload, _breakdown())

    assert proposal.goal == "ship the feature"
    assert proposal.failed is False


def test_non_string_goal_is_ignored():
    payload = json.dumps({"goal": 42, "items": []})
    assert parse_triage_response(payload, _breakdown()).goal == ""


def test_request_asks_for_the_goal():
    assert "GOAL" in render_triage_request(_breakdown())


# ---- digest and resilience ------------------------------------------


def test_digest_excludes_tool_result_bodies():
    """Tool payloads are the bulk and almost never where the ideas live."""
    messages = [
        LLMMessage(role=Role.system, content="system prompt text"),
        LLMMessage(role=Role.user, content="the actual request"),
        LLMMessage(role=Role.tool, content="ENORMOUS", tool_call_id="c1", name="grep"),
        LLMMessage(role=Role.assistant, content="my reply"),
    ]
    digest = render_digest(messages, max_tokens=10_000)

    assert "the actual request" in digest
    assert "my reply" in digest
    assert "ENORMOUS" not in digest
    assert "system prompt text" not in digest


def test_digest_respects_its_token_budget():
    messages = [LLMMessage(role=Role.user, content="word " * 5_000)]
    digest = render_digest(messages, max_tokens=100)
    assert approx_token_count(digest) <= 400  # budget + heading overhead


def test_digest_keeps_the_newest_turns():
    messages = [
        LLMMessage(role=Role.user, content="oldest " * 400),
        LLMMessage(role=Role.user, content="NEWEST TURN"),
    ]
    digest = render_digest(messages, max_tokens=60)
    assert "NEWEST TURN" in digest


def test_digest_of_empty_history_is_empty():
    assert render_digest([], max_tokens=1_000) == ""


@pytest.mark.asyncio
async def test_propose_triage_degrades_on_timeout():
    """Regression: a hanging call left the screen stuck on 'Asking Mistral…'."""
    breakdown = _breakdown()

    async def never_returns(**_kwargs):
        await asyncio.sleep(30)

    proposal = await propose_triage(
        breakdown, complete=never_returns, model=object(), timeout=0.05
    )

    assert proposal.failed is True
    user_item = next(i for i in breakdown.items if i.kind == "user_message")
    assert proposal.actions[user_item.id] == "verbatim"


@pytest.mark.asyncio
async def test_propose_triage_does_not_send_the_live_history_verbatim():
    seen: dict = {}

    async def capture(**kwargs):
        seen.update(kwargs)
        return LLMChunk(message=LLMMessage(role=Role.assistant, content="{}"))

    await propose_triage(
        _breakdown(),
        complete=capture,
        model=object(),
        history=[
            LLMMessage(role=Role.tool, content="BULK", tool_call_id="c1", name="grep")
        ],
    )

    # One synthesised request, not the conversation replayed.
    assert len(seen["messages"]) == 1
    assert "BULK" not in (seen["messages"][0].content or "")
