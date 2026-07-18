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
# Two short attempts beat one long one: the Mistral SDK retries 429s
# internally with backoff, so a single long deadline just dies mid-backoff.
# The second attempt halves the digest to shrink both cost and latency.
PROPOSAL_ATTEMPTS = 2
# Hard ceiling on extracted ideas: bounds the reply size (the timeout's main
# driver) and keeps the inspector list scannable.
MAX_IDEAS = 4
# A lone tool result above this is proposed for removal by the offline
# heuristics — bulk output is what compaction exists to reclaim.
_HEURISTIC_BULK_TOKENS = 1_000
_HEURISTIC_TITLE_CHARS = 60
_HEURISTIC_DETAIL_CHARS = 240
_HEURISTIC_GOAL_CHARS = 100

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


def _describe(exc: BaseException, timeout: float = PROPOSAL_TIMEOUT_SECONDS) -> str:
    """Short, screen-sized reason for the status line."""
    if isinstance(exc, TimeoutError):
        return f"timed out after {timeout:.0f}s"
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


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _clip(text: str, limit: int) -> str:
    """Shorten to ``limit`` without cutting mid-word."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:—-") + "…"


_HEURISTIC_TITLE_PREFIX = "You asked: "


def idea_bullet(idea: Idea) -> str:
    """Render an idea as one bullet line for envelopes and CONTEXT.md.

    Heuristic ideas carry a clip of their own detail as the title; printing
    "clipped title…: full detail" reads as a stutter. The title is only
    written when it adds information beyond the detail.
    """
    core = idea.title.removeprefix(_HEURISTIC_TITLE_PREFIX).rstrip("…").strip()
    if core and idea.detail.startswith(core):
        prefix = (
            _HEURISTIC_TITLE_PREFIX
            if idea.title.startswith(_HEURISTIC_TITLE_PREFIX)
            else ""
        )
        return f"- {prefix}{idea.detail}"
    return f"- {idea.title}: {idea.detail}"


def _user_requests(history: Sequence[LLMMessage]) -> list[str]:
    return [
        _collapse(message.content or "")
        for message in history
        if message.role == Role.user
        and not message.injected
        and (message.content or "").strip()
    ]


# A line starting a list point: "1. Productivité — …", "2) …", "- …", "• …".
_LIST_POINT_RE = re.compile(
    r"^\s{0,3}(?:\d{1,2}[.)]|[-•*])\s+(\S.{3,})\s*$", re.MULTILINE
)
# Ordering words that open an enumeration written as prose paragraphs:
# "Il y a d'abord…", "Ensuite, il y a…", "Enfin…" / "first… then… finally…".
_SEQUENCE_MARKER_RE = re.compile(
    r"\b(d['’]abord|ensuite|enfin|puis|premi[èe]rement|deuxi[èe]mement|"
    r"troisi[èe]mement|first(?:ly)?|second(?:ly)?|third(?:ly)?|then|"
    r"finally|lastly|next)\b",
    re.IGNORECASE,
)
# How deep into a paragraph an ordering word may sit and still count as
# opening it ("Il y a d'abord…" places the marker a few words in).
_SEQUENCE_MARKER_WINDOW = 40
# One ordering word is prose; this many marked paragraphs make an enumeration.
_MIN_SEQUENCED_PARAGRAPHS = 2


def _iter_conversation_texts(history: Sequence[LLMMessage]) -> list[str]:
    return [
        message.content or ""
        for message in history
        if message.role in {Role.user, Role.assistant}
        and not message.injected
        and (message.content or "").strip()
    ]


def _list_points(history: Sequence[LLMMessage]) -> list[str]:
    """Numbered or bulleted list points, in order, deduped.

    When a conversation enumerates options or decisions ("1. …" / "- …"),
    those points ARE the ideas — far better fallback material than whole
    messages.
    """
    points: list[str] = []
    seen: set[str] = set()
    for text in _iter_conversation_texts(history):
        for match in _LIST_POINT_RE.finditer(text):
            point = _collapse(match.group(1))
            key = point.lower()
            if key in seen:
                continue
            seen.add(key)
            points.append(point)
    return points


def _first_sentence(text: str) -> str:
    match = re.search(r"[.!?](?:\s|$)", text)
    return text[: match.end()].strip() if match else text


def _sequenced_paragraphs(history: Sequence[LLMMessage]) -> list[str]:
    """Prose enumerations: paragraphs opened by d'abord/ensuite/enfin & co.

    A single ordering word is just prose; at least two marked paragraphs in
    the same message are required before they count as an enumeration.
    """
    points: list[str] = []
    seen: set[str] = set()
    for text in _iter_conversation_texts(history):
        paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        marked = [
            p
            for p in paragraphs
            if _SEQUENCE_MARKER_RE.search(p[:_SEQUENCE_MARKER_WINDOW])
        ]
        if len(marked) < _MIN_SEQUENCED_PARAGRAPHS:
            continue
        for paragraph in marked:
            collapsed = _collapse(paragraph)
            key = collapsed[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            points.append(collapsed)
    return points


def _heuristic_ideas(history: Sequence[LLMMessage]) -> tuple[Idea, ...]:
    """Ideas without a model, best source first.

    List points beat prose enumerations beat raw user asks: each step down
    trades precision for availability, and something always shows up.
    """
    if points := _list_points(history):
        entries = [(text, text) for text in points[:MAX_IDEAS]]
    elif paragraphs := _sequenced_paragraphs(history):
        entries = [(_first_sentence(text), text) for text in paragraphs[:MAX_IDEAS]]
    else:
        entries = [
            (f"{_HEURISTIC_TITLE_PREFIX}{text}", text)
            for text in _user_requests(history)[-MAX_IDEAS:]
        ]
    return tuple(
        Idea(
            id=f"idea-{slot}",
            title=_clip(title, _HEURISTIC_TITLE_CHARS),
            detail=_clip(detail, _HEURISTIC_DETAIL_CHARS),
        )
        for slot, (title, detail) in enumerate(entries)
    )


def _heuristic_goal(history: Sequence[LLMMessage]) -> str:
    """The opening request, but only when it reads as a goal.

    A short first message ("fix the timeout bug") IS the goal. Clipping a
    long prose message produces something that merely looks like one, so long
    openings claim nothing — the UI then invites the user to state it (g),
    which is honest instead of wrong.
    """
    requests = _user_requests(history)
    if not requests or len(requests[0]) > _HEURISTIC_GOAL_CHARS:
        return ""
    return requests[0]


def heuristic_proposal(
    breakdown: ContextBreakdown,
    history: Sequence[LLMMessage] = (),
    *,
    failure_reason: str = "",
) -> TriageProposal:
    """Suggestions without a model — mechanical rules over the breakdown.

    The inspector promises suggestions every time it opens; when the model is
    rate-limited or down, these rules keep that promise: file reads are
    re-readable from disk, repeated calls supersede each other, and lone bulk
    output is what compaction exists to reclaim. Ideas fall back to the user's
    own requests. ``failed`` stays True so the status line still says the
    model was unavailable.
    """
    actions = dict(TriageProposal.defaults(breakdown).actions)
    reasons: dict[str, str] = {}
    for item in breakdown.triageable_items:
        if item.kind != "tool_result":
            continue
        if item.is_file_target:
            actions[item.id] = "purge"
            reasons[item.id] = "reproducible — re-readable from disk"
        elif item.message_count > 1:
            actions[item.id] = "purge"
            reasons[item.id] = "duplicate calls, last one wins"
        elif item.tokens >= _HEURISTIC_BULK_TOKENS:
            actions[item.id] = "purge"
            reasons[item.id] = "obsolete bulk output"

    return TriageProposal(
        actions,
        reasons,
        _heuristic_ideas(history),
        _heuristic_goal(history),
        failed=True,
        failure_reason=failure_reason,
    )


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
    beats a cache-friendly but unbounded one. ``timeout`` is the total budget,
    split across ``PROPOSAL_ATTEMPTS`` attempts; each retry halves the digest
    so the request gets cheaper as time runs out. When every attempt fails the
    offline heuristics answer instead — the screen always gets suggestions.
    """
    if not breakdown.triageable_items:
        return TriageProposal.defaults(breakdown)

    per_attempt = timeout / PROPOSAL_ATTEMPTS
    failure_reason = ""
    for attempt in range(PROPOSAL_ATTEMPTS):
        digest = render_digest(history, max_tokens=DIGEST_MAX_TOKENS // (2**attempt))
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
                timeout=per_attempt,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # advisory: degrade on failure or timeout
            # Logged, not silent: degrading without a trace made the "Proposal
            # unavailable" state impossible to diagnose from the outside.
            logger.warning(
                "Context triage proposal attempt %d/%d failed",
                attempt + 1,
                PROPOSAL_ATTEMPTS,
                exc_info=exc,
            )
            failure_reason = _describe(exc, per_attempt)
            continue

        proposal = parse_triage_response(result.message.content or "", breakdown)
        if not proposal.failed:
            return proposal
        failure_reason = "unparseable reply"

    return heuristic_proposal(breakdown, history, failure_reason=failure_reason)
