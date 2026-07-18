from __future__ import annotations

import asyncio
import json

import pytest

from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import (
    MAX_IDEAS,
    heuristic_proposal,
    parse_triage_response,
    propose_triage,
    render_digest,
    render_triage_request,
)
from vibe.core.types import FunctionCall, LLMChunk, LLMMessage, Role, ToolCall
from vibe.core.utils.tokens import approx_token_count


def _tool_call(call_id: str, name: str, args: dict) -> ToolCall:
    return ToolCall(
        id=call_id, function=FunctionCall(name=name, arguments=json.dumps(args))
    )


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


# ---- offline heuristic fallback -------------------------------------


def _history_with_requests() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(role=Role.user, content="improve the /context feature"),
        LLMMessage(role=Role.assistant, content="working on it"),
        LLMMessage(role=Role.user, content="also fix the timeout bug"),
    ]


def test_heuristic_proposal_extracts_ideas_from_user_requests():
    proposal = heuristic_proposal(_breakdown(), _history_with_requests())

    assert proposal.failed is True
    assert len(proposal.ideas) == 2
    assert "improve the /context feature" in proposal.ideas[0].detail
    assert "fix the timeout bug" in proposal.ideas[1].detail
    assert proposal.goal.startswith("improve the /context feature")


def test_heuristic_ideas_respect_the_cap():
    history = [
        LLMMessage(role=Role.user, content=f"request number {n}") for n in range(9)
    ]
    proposal = heuristic_proposal(_breakdown(), history)
    assert len(proposal.ideas) == MAX_IDEAS


def test_heuristic_proposal_purges_file_reads_and_duplicates():
    messages = [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(role=Role.user, content="the plan"),
        LLMMessage(
            role=Role.assistant,
            content="",
            tool_calls=[
                _tool_call("f1", "read_file", {"path": "vibe/core/a.py"}),
                _tool_call("g1", "grep", {"pattern": "x"}),
                _tool_call("g2", "grep", {"pattern": "x"}),
            ],
        ),
        LLMMessage(
            role=Role.tool, content="file body", tool_call_id="f1", name="read_file"
        ),
        LLMMessage(role=Role.tool, content="match", tool_call_id="g1", name="grep"),
        LLMMessage(role=Role.tool, content="match", tool_call_id="g2", name="grep"),
    ]
    breakdown = build_breakdown(messages)
    proposal = heuristic_proposal(breakdown, messages)

    file_item = next(i for i in breakdown.triageable_items if i.is_file_target)
    dup_item = next(
        i
        for i in breakdown.triageable_items
        if i.kind == "tool_result" and i.message_count > 1
    )
    assert proposal.actions[file_item.id] == "purge"
    assert "reproducible" in proposal.reasons[file_item.id]
    assert proposal.actions[dup_item.id] == "purge"
    assert "duplicate" in proposal.reasons[dup_item.id]


@pytest.mark.asyncio
async def test_every_attempt_failing_still_yields_suggestions():
    """The inspector's promise: the model may die, the suggestions may not."""

    async def failing(**_kwargs):
        raise RuntimeError("rate limited")

    proposal = await propose_triage(
        _breakdown(),
        complete=failing,
        model=object(),
        history=_history_with_requests(),
        timeout=0.5,
    )

    assert proposal.failed is True
    assert len(proposal.ideas) == 2
    assert proposal.goal != ""


def test_heuristic_ideas_surface_numbered_points():
    """A '1. / 2. / 3.' enumeration in the conversation IS the ideas list."""
    history = [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(
            role=Role.user,
            content=(
                "Choisis parmi ces options :\n"
                "1. Productivité — organiser tes tâches et gagner du temps\n"
                "2. Créativité — trouver des idées pour un projet\n"
                "3. Apprentissage — comprendre un concept ou une compétence\n"
                "Réponds avec le numéro correspondant."
            ),
        ),
        LLMMessage(role=Role.assistant, content="Je choisis le point 2."),
    ]
    proposal = heuristic_proposal(_breakdown(), history)

    titles = [idea.title for idea in proposal.ideas]
    assert len(titles) == 3
    assert titles[0].startswith("Productivité")
    assert titles[1].startswith("Créativité")
    assert titles[2].startswith("Apprentissage")


def test_numbered_points_are_deduped_and_capped():
    history = [
        LLMMessage(role=Role.user, content="1. same point\n2. other point"),
        LLMMessage(
            role=Role.assistant,
            content="1. same point\n2. third one\n3. fourth one\n4. fifth one",
        ),
    ]
    proposal = heuristic_proposal(_breakdown(), history)

    titles = [idea.title for idea in proposal.ideas]
    assert len(titles) == MAX_IDEAS
    assert titles.count("same point") == 1


def test_heuristic_ideas_surface_prose_enumerations():
    """Options written as prose paragraphs (d'abord/ensuite/enfin) are ideas."""
    history = [
        LLMMessage(role=Role.system, content="system"),
        LLMMessage(
            role=Role.user,
            content=(
                "Bonjour ! Je prépare un voyage et je te présente les options.\n"
                "Il y a d'abord tout l'appel du grand air et des sensations "
                "fortes. Randonnées, nuits sous les étoiles, kayak.\n"
                "Ensuite, il y a la richesse des lieux chargés d'histoire et "
                "de traditions. Musées, marchés colorés, cuisine locale.\n"
                "Enfin, il y a le besoin tout aussi précieux de se reposer et "
                "de se recentrer. Plage tranquille, spa, grasses matinées.\n"
                "Alors, vers quoi as-tu envie de partir cette fois-ci ?"
            ),
        ),
        LLMMessage(role=Role.assistant, content="Je propose la nature."),
    ]
    proposal = heuristic_proposal(_breakdown(), history)

    details = [idea.detail for idea in proposal.ideas]
    assert len(details) == 3
    assert "grand air" in details[0]
    assert "chargés d'histoire" in details[1]
    assert "se reposer" in details[2]
    # Titles are the opening sentence of each option, clipped for the row.
    assert proposal.ideas[0].title.startswith("Il y a d'abord")


def test_a_lone_ordering_word_is_not_an_enumeration():
    history = [
        LLMMessage(
            role=Role.user,
            content="Enfin bref, corrige juste le bug du timeout.\nMerci !",
        )
    ]
    proposal = heuristic_proposal(_breakdown(), history)

    # Falls through to the user-request fallback, not paragraph extraction.
    assert len(proposal.ideas) == 1
    assert proposal.ideas[0].title.startswith("You asked:")


def test_bulleted_points_also_become_ideas():
    history = [
        LLMMessage(
            role=Role.assistant,
            content=(
                "Voici les thèmes retenus :\n"
                "- l'aventure en pleine nature\n"
                "- la découverte culturelle et patrimoniale\n"
                "- le repos et le bien-être\n"
            ),
        )
    ]
    proposal = heuristic_proposal(_breakdown(), history)

    titles = [idea.title for idea in proposal.ideas]
    assert titles == [
        "l'aventure en pleine nature",
        "la découverte culturelle et patrimoniale",
        "le repos et le bien-être",
    ]


def test_heuristic_goal_claims_nothing_for_long_prose_openings():
    """A clipped prose message merely looks like a goal — claim nothing."""
    history = [
        LLMMessage(
            role=Role.user,
            content=(
                "Bonjour ! Je suis ravi de pouvoir t'accompagner aujourd'hui, "
                "et avant d'entrer dans le vif du sujet, j'aimerais prendre le "
                "temps de te présenter clairement ce que je peux t'apporter. " * 3
            ),
        )
    ]
    assert heuristic_proposal(_breakdown(), history).goal == ""


def test_heuristic_goal_keeps_a_short_opening_request():
    history = [LLMMessage(role=Role.user, content="fix the timeout bug in /context")]
    proposal = heuristic_proposal(_breakdown(), history)
    assert proposal.goal == "fix the timeout bug in /context"


def test_idea_bullet_does_not_stutter_for_clipped_titles():
    from vibe.core.context_inspector.triage import Idea, idea_bullet

    detail = "Il y a d'abord tout l'appel du grand air et des sensations fortes."
    clipped = Idea(id="i0", title=detail[:40] + "…", detail=detail)
    assert idea_bullet(clipped) == f"- {detail}"

    asked = Idea(id="i1", title="You asked: fix the bug", detail="fix the bug now")
    assert idea_bullet(asked) == "- You asked: fix the bug now"

    real = Idea(id="i2", title="Keep purge keyed", detail="Indices shift.")
    assert idea_bullet(real) == "- Keep purge keyed: Indices shift."
