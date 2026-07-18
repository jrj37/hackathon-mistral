"""Translation of triage choices into concrete compaction inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vibe.core.context_inspector.breakdown import (
    ContextBreakdown,
    message_key,
    message_tokens,
)
from vibe.core.context_inspector.triage import (
    DEFAULT_ACTIONS,
    Idea,
    TriageAction,
    idea_bullet,
)
from vibe.core.types import LLMMessage, Role
from vibe.core.utils.tokens import approx_token_count

PURGED_PLACEHOLDER = "[purged during context triage]"


@dataclass(frozen=True)
class TriagePlan:
    """What the user's choices mean for the next compaction.

    Purges are addressed by stable message key rather than position: the
    message list can shift between the moment the user decides and the moment
    compaction runs.
    """

    purge_keys: frozenset[str]
    preserve_messages: tuple[LLMMessage, ...]
    purged_tokens: int
    preserved_tokens: int
    summarized_tokens: int
    summary_instructions: str = ""

    @property
    def has_changes(self) -> bool:
        return bool(
            self.purge_keys or self.preserve_messages or self.summary_instructions
        )


def _preserved_message(label: str, content: str) -> LLMMessage:
    return LLMMessage(role=Role.user, content=f"[{label}]\n{content}", injected=True)


def _render_kept_ideas(ideas: Sequence[Idea]) -> str:
    lines = [
        "The user reviewed this conversation and chose to carry the following "
        "ideas forward. They are preserved verbatim elsewhere in this message; "
        "treat them as settled and do not contradict or drop them.",
        "",
    ]
    lines.extend(idea_bullet(idea) for idea in ideas)
    return "\n".join(lines)


def _render_idea_instructions(ideas: Sequence[Idea]) -> str:
    titles = "; ".join(idea.title for idea in ideas)
    return (
        "The user explicitly asked to keep these ideas. Cover every one of them "
        f"in your summary, with enough detail to act on: {titles}."
    )


def _render_goal_instructions(goal: str) -> str:
    return (
        f"The user confirmed their goal for this session: {goal} "
        "Organize the summary around that goal and keep everything needed to "
        "pursue it."
    )


def build_plan(
    breakdown: ContextBreakdown,
    actions: Mapping[str, TriageAction],
    messages: Sequence[LLMMessage],
    kept_ideas: Sequence[Idea] = (),
    *,
    goal: str = "",
) -> TriagePlan:
    """Turn per-item actions, kept ideas, and the goal into compaction inputs.

    ``goal`` is the user-confirmed session goal; it steers the summarizer but
    guarantees nothing by itself — the guarantees are the verbatim copies and
    the mechanical purge.

    Kept ideas get both belt and braces: their text is copied into the envelope
    verbatim, and the summarizer is instructed to cover them. The verbatim copy
    is the guarantee; the instruction only improves the prose around it.

    User messages marked ``verbatim`` are left to the existing
    ``collect_prior_user_messages`` path — re-adding them here would duplicate
    them in the envelope.
    """
    purge_keys: set[str] = set()
    preserve: list[LLMMessage] = []
    purged_tokens = 0
    preserved_tokens = 0
    summarized_tokens = 0

    for item in breakdown.triageable_items:
        action = actions.get(item.id, DEFAULT_ACTIONS.get(item.kind, "summarize"))
        if action == "purge":
            purge_keys.update(item.message_keys)
            purged_tokens += item.tokens
            continue
        if action != "verbatim":
            summarized_tokens += item.tokens
            continue

        preserved_tokens += item.tokens
        if item.kind == "user_message":
            continue
        for index in item.message_indices:
            content = (messages[index].content or "").strip()
            if content:
                preserve.append(_preserved_message(item.label, content))

    if kept_ideas:
        ideas_text = _render_kept_ideas(kept_ideas)
        preserve.append(_preserved_message("Ideas you chose to keep", ideas_text))
        preserved_tokens += approx_token_count(ideas_text)

    instruction_parts = [
        part
        for part in (
            _render_goal_instructions(goal.strip()) if goal.strip() else "",
            _render_idea_instructions(kept_ideas) if kept_ideas else "",
        )
        if part
    ]
    return TriagePlan(
        purge_keys=frozenset(purge_keys),
        preserve_messages=tuple(preserve),
        purged_tokens=purged_tokens,
        preserved_tokens=preserved_tokens,
        summarized_tokens=summarized_tokens,
        summary_instructions="\n\n".join(instruction_parts),
    )


def apply_purge(
    messages: Sequence[LLMMessage], purge_keys: frozenset[str]
) -> list[LLMMessage]:
    """Copy of ``messages`` with purged content removed.

    Tool results and assistant turns that carry tool calls keep their slot with
    a placeholder body: dropping them would orphan the other half of the pair
    and the API rejects that. Everything else is omitted outright. The system
    prompt is never purgeable, so slot 0 always survives.
    """
    if not purge_keys:
        return list(messages)

    kept: list[LLMMessage] = []
    for index, message in enumerate(messages):
        if message_key(index, message) not in purge_keys:
            kept.append(message)
            continue
        must_keep_slot = message.role == Role.tool or bool(message.tool_calls)
        if must_keep_slot:
            kept.append(message.model_copy(update={"content": PURGED_PLACEHOLDER}))
    return kept


# A compaction summary runs roughly a tenth of what it summarizes, with a
# floor (even a tiny history yields a few sentences) and a ceiling (the
# summarizer is told to be concise however much it is given).
_SUMMARY_COMPRESSION = 0.1
_SUMMARY_FLOOR = 150
_SUMMARY_CEILING = 2_000


def estimated_summary_tokens(summarized_tokens: int) -> int:
    if summarized_tokens <= 0:
        return 0
    scaled = round(summarized_tokens * _SUMMARY_COMPRESSION)
    return max(_SUMMARY_FLOOR, min(_SUMMARY_CEILING, scaled))


def projected_tokens(breakdown: ContextBreakdown, plan: TriagePlan) -> int:
    """Rough post-compaction size, for the live figure in the inspector.

    The estimate scales with what is actually being summarized. A fixed
    estimate made dropping material look like it *grew* the context whenever
    the system prompt dominated — the figure has to move when the user's
    choices move.
    """
    system_tokens = sum(
        item.tokens for item in breakdown.items if item.kind == "system_prompt"
    )
    return (
        system_tokens
        + plan.preserved_tokens
        + estimated_summary_tokens(plan.summarized_tokens)
    )


def purged_message_tokens(
    messages: Sequence[LLMMessage], purge_keys: frozenset[str]
) -> int:
    """Tokens actually reclaimed once placeholders are accounted for."""
    return sum(
        message_tokens(message)
        for index, message in enumerate(messages)
        if message_key(index, message) in purge_keys
    )
