"""Model-proposed triage of context items.

The proposal is advisory: every failure mode degrades to ``DEFAULT_ACTIONS``
so the inspector stays usable when the model is slow, offline, or returns
something unparseable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import TYPE_CHECKING, Literal, get_args

from vibe.core.context_inspector.breakdown import ContextBreakdown, ItemKind
from vibe.core.types import LLMMessage, Role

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

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TRIAGE_INSTRUCTIONS = """\
You are helping a developer decide what to keep before compacting an agent \
conversation that is running out of context.

For every item below choose exactly one action:
- "verbatim": preserve the text word for word. Reserve this for material that \
loses its value when paraphrased — the task the user set, plans, explicit \
constraints, decisions.
- "summarize": fold into the compaction summary. The default for narrative \
progress.
- "purge": drop entirely without reading it into the summary. Use for bulky, \
superseded, or redundant tool output — file reads that were re-read later, \
searches that found nothing, listings already acted upon.

Be decisive: purging bulk tool output is what reclaims context. Preserving \
everything defeats the purpose.

Reply with JSON only, no prose:
{"items": [{"id": "<item id>", "action": "<action>", "reason": "<max 8 \
words>"}]}"""


@dataclass(frozen=True)
class TriageProposal:
    """Per-item actions and reasons, keyed by ``ContextItem.id``."""

    actions: dict[str, TriageAction]
    reasons: dict[str, str]
    failed: bool = False

    @classmethod
    def defaults(
        cls, breakdown: ContextBreakdown, *, failed: bool = False
    ) -> TriageProposal:
        return cls(
            actions={
                item.id: DEFAULT_ACTIONS.get(item.kind, "summarize")
                for item in breakdown.items
            },
            reasons={},
            failed=failed,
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


def _coerce_action(raw: object) -> TriageAction | None:
    if not isinstance(raw, str):
        return None
    value = raw.strip().lower()
    return value if value in TRIAGE_ACTIONS else None  # type: ignore[return-value]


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

    entries = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return TriageProposal(proposal.actions, {}, failed=True)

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

    return TriageProposal(actions, reasons)


async def propose_triage(
    breakdown: ContextBreakdown,
    *,
    complete: CompletionFn,
    model: ModelConfig,
    history: Sequence[LLMMessage] = (),
) -> TriageProposal:
    """Ask the model which items to keep; never raises.

    Rides on ``history`` so the request reuses the conversation's token prefix
    and the model can judge items against what actually happened.
    """
    if not breakdown.triageable_items:
        return TriageProposal.defaults(breakdown)

    request = LLMMessage(role=Role.user, content=render_triage_request(breakdown))
    try:
        result = await complete(
            model=model,
            messages=[*history, request],
            tools=None,
            tool_choice=None,
            call_type="secondary_call",
        )
    except Exception:  # advisory call: any failure degrades to defaults
        return TriageProposal.defaults(breakdown, failed=True)

    return parse_triage_response(result.message.content or "", breakdown)
