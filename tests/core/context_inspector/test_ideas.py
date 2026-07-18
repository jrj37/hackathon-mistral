"""Idea extraction, selection, and the projection figure."""

from __future__ import annotations

import json

from vibe.core.context_inspector.apply import build_plan, projected_tokens
from vibe.core.context_inspector.breakdown import build_breakdown
from vibe.core.context_inspector.triage import Idea, parse_triage_response
from vibe.core.types import LLMMessage, Role


def _messages() -> list[LLMMessage]:
    return [
        LLMMessage(role=Role.system, content="sys " * 2000),
        LLMMessage(role=Role.user, content="improve the /context feature"),
        LLMMessage(
            role=Role.tool, content="bulk " * 500, tool_call_id="c1", name="grep"
        ),
    ]


def _breakdown():
    return build_breakdown(_messages())


def _idea(n: int = 0, keep: bool = True) -> Idea:
    return Idea(
        id=f"idea-{n}",
        title=f"Improve feature {n}",
        detail=f"Add idea-level selection to /context, item {n}.",
        keep=keep,
    )


# ---- parsing -------------------------------------------------------


def test_ideas_are_parsed_from_the_response():
    payload = json.dumps({
        "items": [],
        "ideas": [
            {
                "title": "Idea-level selection",
                "detail": "Let the user pick ideas to keep in /context.",
                "keep": True,
            }
        ],
    })
    proposal = parse_triage_response(payload, _breakdown())

    assert len(proposal.ideas) == 1
    assert proposal.ideas[0].title == "Idea-level selection"
    assert proposal.ideas[0].keep is True


def test_ideas_default_to_kept_when_the_flag_is_absent():
    payload = json.dumps({"items": [], "ideas": [{"title": "t", "detail": "d"}]})
    assert parse_triage_response(payload, _breakdown()).ideas[0].keep is True


def test_idea_without_detail_is_skipped():
    payload = json.dumps({
        "items": [],
        "ideas": [{"title": "no detail"}, {"title": "ok", "detail": "real detail"}],
    })
    ideas = parse_triage_response(payload, _breakdown()).ideas
    assert len(ideas) == 1
    assert ideas[0].detail == "real detail"


def test_idea_without_title_falls_back_to_its_detail():
    payload = json.dumps({"items": [], "ideas": [{"detail": "the detail"}]})
    assert parse_triage_response(payload, _breakdown()).ideas[0].title == "the detail"


def test_broken_items_block_still_yields_ideas():
    """A malformed items list must not cost the user their ideas."""
    payload = json.dumps({
        "items": "not a list",
        "ideas": [{"title": "t", "detail": "survives"}],
    })
    proposal = parse_triage_response(payload, _breakdown())

    assert len(proposal.ideas) == 1
    assert proposal.failed is False


def test_ideas_are_capped_at_four():
    """The prompt asks for at most 4; a chatty model must not overflow the UI."""
    payload = json.dumps({
        "items": [],
        "ideas": [{"title": f"t{n}", "detail": f"detail {n}"} for n in range(9)],
    })
    ideas = parse_triage_response(payload, _breakdown()).ideas

    assert len(ideas) == 4
    assert [i.title for i in ideas] == ["t0", "t1", "t2", "t3"]


def test_missing_ideas_block_is_not_a_failure():
    payload = json.dumps({"items": []})
    proposal = parse_triage_response(payload, _breakdown())
    assert proposal.ideas == ()
    assert proposal.failed is False


# ---- kept ideas reach the compaction -------------------------------


def test_kept_ideas_are_preserved_verbatim_in_the_plan():
    messages = _messages()
    plan = build_plan(_breakdown(), {}, messages, [_idea(1)])

    preserved = " ".join(m.content or "" for m in plan.preserve_messages)
    assert "Add idea-level selection to /context, item 1." in preserved


def test_kept_ideas_also_instruct_the_summarizer():
    plan = build_plan(_breakdown(), {}, _messages(), [_idea(1), _idea(2)])

    assert "Improve feature 1" in plan.summary_instructions
    assert "Improve feature 2" in plan.summary_instructions


def test_no_kept_ideas_leaves_the_summary_instructions_empty():
    plan = build_plan(_breakdown(), {}, _messages(), [])
    assert plan.summary_instructions == ""
    assert plan.preserve_messages == ()


def test_goal_reaches_the_summary_instructions():
    plan = build_plan(_breakdown(), {}, _messages(), goal="improve /context UX")

    assert "improve /context UX" in plan.summary_instructions
    assert plan.has_changes is True


def test_goal_and_kept_ideas_share_the_summary_instructions():
    plan = build_plan(_breakdown(), {}, _messages(), [_idea(1)], goal="ship /context")

    assert "ship /context" in plan.summary_instructions
    assert "Improve feature 1" in plan.summary_instructions


def test_blank_goal_adds_no_instructions():
    plan = build_plan(_breakdown(), {}, _messages(), goal="   ")
    assert plan.summary_instructions == ""


def test_multiple_ideas_are_all_carried():
    ideas = [_idea(n) for n in range(5)]
    plan = build_plan(_breakdown(), {}, _messages(), ideas)

    preserved = " ".join(m.content or "" for m in plan.preserve_messages)
    for n in range(5):
        assert f"item {n}." in preserved


# ---- projection ----------------------------------------------------


def test_dropping_material_lowers_the_projection():
    """Regression: the figure used to rise when the system prompt dominated."""
    breakdown = _breakdown()
    tool_item = next(i for i in breakdown.triageable_items if i.kind == "tool_result")

    summarized = build_plan(breakdown, {tool_item.id: "summarize"}, _messages())
    dropped = build_plan(breakdown, {tool_item.id: "purge"}, _messages())

    assert projected_tokens(breakdown, dropped) < projected_tokens(
        breakdown, summarized
    )


def test_projection_never_exceeds_the_current_size_when_dropping_everything():
    breakdown = _breakdown()
    actions = {i.id: "purge" for i in breakdown.triageable_items}
    plan = build_plan(breakdown, actions, _messages())

    assert projected_tokens(breakdown, plan) <= breakdown.total_tokens


def test_keeping_more_ideas_raises_the_projection():
    breakdown = _breakdown()
    few = build_plan(breakdown, {}, _messages(), [_idea(1)])
    many = build_plan(breakdown, {}, _messages(), [_idea(n) for n in range(8)])

    assert projected_tokens(breakdown, many) > projected_tokens(breakdown, few)
