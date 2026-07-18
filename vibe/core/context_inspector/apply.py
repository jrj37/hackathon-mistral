"""Translation of triage choices into concrete compaction inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vibe.core.context_inspector.breakdown import (
    ContextBreakdown,
    message_key,
    message_tokens,
)
from vibe.core.context_inspector.triage import DEFAULT_ACTIONS, TriageAction
from vibe.core.types import LLMMessage, Role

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

    @property
    def has_changes(self) -> bool:
        return bool(self.purge_keys or self.preserve_messages)


def _preserved_message(label: str, content: str) -> LLMMessage:
    return LLMMessage(role=Role.user, content=f"[{label}]\n{content}", injected=True)


def build_plan(
    breakdown: ContextBreakdown,
    actions: Mapping[str, TriageAction],
    messages: Sequence[LLMMessage],
) -> TriagePlan:
    """Turn per-item actions into purge indices and verbatim messages.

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

    return TriagePlan(
        purge_keys=frozenset(purge_keys),
        preserve_messages=tuple(preserve),
        purged_tokens=purged_tokens,
        preserved_tokens=preserved_tokens,
        summarized_tokens=summarized_tokens,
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


def projected_tokens(
    breakdown: ContextBreakdown, plan: TriagePlan, *, summary_estimate: int = 1_500
) -> int:
    """Rough post-compaction size, for the live figure in the inspector."""
    system_tokens = sum(
        item.tokens for item in breakdown.items if item.kind == "system_prompt"
    )
    return system_tokens + plan.preserved_tokens + summary_estimate


def purged_message_tokens(
    messages: Sequence[LLMMessage], purge_keys: frozenset[str]
) -> int:
    """Tokens actually reclaimed once placeholders are accounted for."""
    return sum(
        message_tokens(message)
        for index, message in enumerate(messages)
        if message_key(index, message) in purge_keys
    )
