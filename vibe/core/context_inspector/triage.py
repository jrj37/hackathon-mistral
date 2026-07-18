"""Model-proposed triage of context items.

The proposal is advisory: every failure mode degrades to ``DEFAULT_ACTIONS``
so the inspector stays usable when the model is slow, offline, or returns
something unparseable.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import TYPE_CHECKING, Literal, get_args

from vibe.core.context_inspector.breakdown import ContextBreakdown, ItemKind
from vibe.core.logger import logger
from vibe.core.types import LLMMessage, Role
from vibe.core.utils.tokens import approx_token_count, truncate_middle_to_tokens

if TYPE_CHECKING:
    from vibe.core.compaction.manager import CompletionFn
    from vibe.core.config import ModelConfig

TriageAction = Literal["verbatim", "summarize", "purge"]
TRIAGE_ACTIONS: tuple[TriageAction, ...] = get_args(TriageAction)

# What each kind falls back to with no proposal: user intent is preserved
# exactly, everything else is summarized — i.e. today's compaction behaviour.
DEFAULT_ACTIONS: dict[ItemKind, TriageAction] = {
    "system_prompt": "verbatim",
    "user_message": "verbatim",
    "compaction_summary": "summarize",
    "assistant": "summarize",
    "tool_result": "summarize",
}

# The user is watching this screen, so the request is bounded rather than
# cache-friendly, and it always resolves within a predictable wait. The digest
# budget and the idea cap both exist to keep the round-trip short: a 12k-token
# digest plus an exhaustive JSON reply routinely blew past the old 45s timeout
# (the backend was still generating when the deadline hit).
DIGEST_MAX_TOKENS = 6_000
PROPOSAL_TIMEOUT_SECONDS = 90.0
# Hard ceiling on extracted ideas: bounds the reply size (the timeout's main
# driver) and keeps the inspector list scannable.
MAX_IDEAS = 4

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TRIAGE_INSTRUCTIONS = """\
You are helping a developer decide what to keep before compacting an agent \
conversation that is running out of context.

First, state the user's GOAL: one sentence naming what they are trying to \
achieve in this session, plus any constraints they stated (deadline, scope, \
"don't touch X"). The inspector shows it back to the user as "is this your \
goal?", so it must be recognisable to them at a glance.

For every item below choose exactly one action:
- "verbatim": preserve the text word for word. Reserve this for material that \
loses its value when paraphrased — the task the user set, plans, explicit \
constraints, decisions.
- "summarize": fold into the compaction summary. The default for narrative \
progress.
- "purge": drop entirely without reading it into the summary. Use for bulky, \
superseded, or redundant tool output — file reads that were re-read later, \
searches that found nothing, listings already acted upon. In the reason, \
prefer the words "duplicate", "obsolete", or "reproducible" when they apply: \
the user decides from that one word.

Be decisive: purging bulk tool output is what reclaims context. Preserving \
everything defeats the purpose. Judge every item against the goal you stated.

Keep your reply SHORT: list only the items whose action differs from the \
default (user messages default to "verbatim", everything else to \
"summarize"). Items you omit keep their default, so omission is a valid \
answer.

Then, separately, extract the IDEAS this conversation produced — the things \
that would be a genuine loss if they vanished. An idea is a decision taken, a \
plan agreed, a constraint stated, a design chosen, a bug diagnosed, or an \
improvement proposed for a feature. Not a narration of what happened.

For each idea write a "detail" that stands on its own: someone reading only \
that sentence, with no other context, must be able to act on it. Name the \
feature, file, or bug it concerns. Give AT MOST 4 ideas — pick only the most \
valuable ones.

Reply with JSON only, no prose:
{"goal": "<one sentence: what the user is trying to achieve, plus stated \
constraints>",
 "items": [{"id": "<item id>", "action": "<action>", "reason": "<max 8 \
words>"}],
 "ideas": [{"title": "<max 8 words>", "detail": "<1-3 self-contained \
sentences>", "keep": true}]}  // at most 4 ideas"""


@dataclass(frozen=True)
class Idea:
    """One decision, plan, or constraint the conversation produced.

    ``keep`` carries the model's recommendation; the user's toggle in the
    inspector is what actually decides.
    """

    id: str
    title: str
    detail: str
    keep: bool = True


@dataclass(frozen=True)
class TriageProposal:
    """Per-item actions and reasons, keyed by ``ContextItem.id``.

    ``goal`` is the model's one-sentence reading of what the user is trying to
    achieve; the inspector shows it back as "is this your goal?" for the user
    to confirm or rewrite.
    """

    actions: dict[str, TriageAction]
    reasons: dict[str, str]
    ideas: tuple[Idea, ...] = ()
    goal: str = ""
    failed: bool = False
    failure_reason: str = ""

    @classmethod
    def defaults(
        cls,
        breakdown: ContextBreakdown,
        *,
        failed: bool = False,
        failure_reason: str = "",
    ) -> TriageProposal:
        return cls(
            actions={
                item.id: DEFAULT_ACTIONS.get(item.kind, "summarize")
                for item in breakdown.items
            },
            reasons={},
            failed=failed,
            failure_reason=failure_reason,
        )


def render_triage_request(breakdown: ContextBreakdown) -> str:
    """Describe the breakdown compactly enough to fit alongside the history."""
    lines = [_TRIAGE_INSTRUCTIONS, "", "## Context items", ""]
    for item in breakdown.triageable_items:
        share = (
            round(100 * item.tokens / breakdown.total_tokens)
            if breakdown.total_tokens
            else 0
        )
        lines.append(
            f"- id={item.id} | {item.label} | ~{item.tokens:,} tokens ({share}%)"
        )
        if item.preview:
            lines.append(f"  preview: {item.preview}")
    return "\n".join(lines)


def _describe(exc: BaseException) -> str:
    """Short, screen-sized reason for the status line."""
    if isinstance(exc, TimeoutError):
        return f"timed out after {PROPOSAL_TIMEOUT_SECONDS:.0f}s"
    detail = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    name = type(exc).__name__
    return f"{name}: {detail[:80]}" if detail else name


def _coerce_action(raw: object) -> TriageAction | None:
    if not isinstance(raw, str):
        return None
    value = raw.strip().lower()
    return value if value in TRIAGE_ACTIONS else None  # type: ignore[return-value]


def _parse_ideas(payload: object) -> tuple[Idea, ...]:
    """Read the ideas block, skipping anything malformed.

    Ideas are independent of item triage: a broken ideas list must not cost
    the user their per-item actions, and vice versa.
    """
    entries = payload.get("ideas") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return ()

    ideas: list[Idea] = []
    for entry in entries:
        if len(ideas) >= MAX_IDEAS:
            break
        if not isinstance(entry, dict):
            continue
        detail = entry.get("detail")
        if not isinstance(detail, str) or not detail.strip():
            continue
        title = entry.get("title")
        clean_title = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else detail.strip()
        )
        ideas.append(
            Idea(
                id=f"idea-{len(ideas)}",
                title=clean_title,
                detail=detail.strip(),
                keep=entry.get("keep") is not False,
            )
        )
    return tuple(ideas)


def _parse_goal(payload: object) -> str:
    goal = payload.get("goal") if isinstance(payload, dict) else None
    return goal.strip() if isinstance(goal, str) else ""


def parse_triage_response(text: str, breakdown: ContextBreakdown) -> TriageProposal:
    """Read a triage payload, falling back per item on anything malformed.

    Tolerant by design — a single bad entry must not cost the user the whole
    proposal.
    """
    proposal = TriageProposal.defaults(breakdown)
    match = _JSON_BLOCK_RE.search(text or "")
    if match is None:
        return TriageProposal(proposal.actions, {}, failed=True)

    try:
        payload = json.loads(match.group(0))
    except ValueError:
        return TriageProposal(proposal.actions, {}, failed=True)

    goal = _parse_goal(payload)
    ideas = _parse_ideas(payload)
    entries = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        # Goal and ideas may still have parsed; keep what survived.
        return TriageProposal(
            proposal.actions, {}, ideas, goal, failed=not (ideas or goal)
        )

    actions = dict(proposal.actions)
    reasons: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item_id = entry.get("id")
        if not isinstance(item_id, str) or breakdown.item_by_id(item_id) is None:
            continue
        action = _coerce_action(entry.get("action"))
        if action is None:
            continue
        actions[item_id] = action
        reason = entry.get("reason")
        if isinstance(reason, str) and reason.strip():
            reasons[item_id] = reason.strip()

    return TriageProposal(actions, reasons, ideas, goal)


def render_digest(messages: Sequence[LLMMessage], *, max_tokens: int) -> str:
    """Newest-first digest of the conversation, within a token budget.

    Tool result *bodies* are deliberately excluded. They are the bulk of the
    context but almost never where the ideas live, and sending them makes the
    proposal slowest exactly when the context is large — i.e. whenever
    ``/context`` is worth opening. Their existence still shows up in the item
    list, which the request carries separately.
    """
    blocks: list[str] = []
    remaining = max_tokens
    for message in reversed(list(messages)):
        if message.role in {Role.system, Role.tool}:
            continue
        text = (message.content or "").strip()
        if not text:
            continue
        if remaining <= 0:
            break
        if approx_token_count(text) > remaining:
            text = truncate_middle_to_tokens(text, remaining)
        remaining -= approx_token_count(text)
        blocks.append(f"### {message.role.value}\n{text}")

    blocks.reverse()
    return "\n\n".join(blocks)


async def propose_triage(
    breakdown: ContextBreakdown,
    *,
    complete: CompletionFn,
    model: ModelConfig,
    history: Sequence[LLMMessage] = (),
    timeout: float = PROPOSAL_TIMEOUT_SECONDS,
) -> TriageProposal:
    """Ask the model which items to keep; never raises, never hangs.

    Sends a bounded digest rather than the live history: the inspector is a
    foreground screen the user is staring at, so a bounded, predictable request
    beats a cache-friendly but unbounded one.
    """
    if not breakdown.triageable_items:
        return TriageProposal.defaults(breakdown)

    digest = render_digest(history, max_tokens=DIGEST_MAX_TOKENS)
    content = render_triage_request(breakdown)
    if digest:
        content += f"\n\n## Conversation\n{digest}"

    try:
        result = await asyncio.wait_for(
            complete(
                model=model,
                messages=[LLMMessage(role=Role.user, content=content)],
                tools=None,
                tool_choice=None,
                call_type="secondary_call",
            ),
            timeout=timeout,
        )
    except Exception as exc:  # advisory: degrade on failure or timeout
        # Logged, not silent: degrading without a trace made the "Proposal
        # unavailable" state impossible to diagnose from the outside.
        logger.warning("Context triage proposal failed", exc_info=exc)
        return TriageProposal.defaults(
            breakdown, failed=True, failure_reason=_describe(exc)
        )

    return parse_triage_response(result.message.content or "", breakdown)
