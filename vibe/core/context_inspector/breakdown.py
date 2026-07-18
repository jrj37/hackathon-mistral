"""Mechanical decomposition of a conversation into weighted context items.

No model call happens here: the breakdown is pure arithmetic over the message
list, so ``/context`` can render instantly and stays useful even when the
triage proposal is unavailable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from typing import Literal

from vibe.core.types import LLMMessage, Role
from vibe.core.utils.tokens import approx_token_count

ItemKind = Literal[
    "system_prompt", "user_message", "assistant", "tool_result", "compaction_summary"
]

# Argument keys that identify what a tool acted on, most specific first.
_TARGET_KEYS = (
    "file_path",
    "path",
    "filename",
    "file",
    "notebook_path",
    "command",
    "pattern",
    "url",
    "query",
)
_PREVIEW_CHARS = 200
_MAX_LABEL_TARGET_CHARS = 48


def message_key(index: int, message: LLMMessage) -> str:
    """Stable identity for a message, usable after the list has shifted.

    Positions are not safe to hold onto: ``_fill_missing_tool_responses``
    inserts synthetic tool replies during ``compact()``, so an index captured
    while the inspector was open would point at the wrong message by the time
    the purge runs.
    """
    if message.message_id:
        return f"id:{message.message_id}"
    if message.tool_call_id:
        return f"tool:{message.tool_call_id}"
    return f"pos:{index}"


@dataclass(frozen=True)
class ContextItem:
    """One triageable slice of the context, covering one or more messages."""

    id: str
    kind: ItemKind
    label: str
    tokens: int
    message_indices: tuple[int, ...]
    message_keys: tuple[str, ...] = ()
    preview: str = ""
    # Grouping target for tool results ("vibe/core/", "pytest", …). Lets the
    # inspector split file reads from other tool output; empty for messages.
    target: str = ""

    @property
    def is_file_target(self) -> bool:
        return self.kind == "tool_result" and "/" in self.target

    @property
    def message_count(self) -> int:
        return len(self.message_indices)


@dataclass(frozen=True)
class ContextBreakdown:
    """Every context item plus the totals ``/context`` reports."""

    items: tuple[ContextItem, ...] = ()
    total_tokens: int = 0
    message_count: int = 0
    kind_totals: dict[ItemKind, int] = field(default_factory=dict)

    def item_by_id(self, item_id: str) -> ContextItem | None:
        return next((item for item in self.items if item.id == item_id), None)

    @property
    def triageable_items(self) -> tuple[ContextItem, ...]:
        """Items the user may act on — the system prompt is always kept."""
        return tuple(item for item in self.items if item.kind != "system_prompt")


def message_tokens(message: LLMMessage) -> int:
    """Approximate cost of a message, tool-call arguments included."""
    total = approx_token_count(message.content or "")
    for call in message.tool_calls or []:
        if call.function is not None:
            total += approx_token_count(call.function.name or "")
            total += approx_token_count(call.function.arguments or "")
    return total


def _preview(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= _PREVIEW_CHARS:
        return collapsed
    return collapsed[:_PREVIEW_CHARS] + "…"


def _parse_arguments(raw: str | None) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _target_from_arguments(arguments: str | None) -> str | None:
    """Best-effort label for what a tool call acted on."""
    parsed = _parse_arguments(arguments)
    for key in _TARGET_KEYS:
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _group_target(target: str | None) -> str:
    """Collapse a target to a grouping key so related calls land together.

    Paths group by parent directory and commands by their first word, which is
    what makes "read_file × 12 — vibe/core/" possible instead of twelve rows.
    """
    if not target:
        return ""
    if "/" in target and " " not in target:
        parent = target.rsplit("/", 1)[0]
        return f"{parent}/" if parent else "/"
    return target.split()[0]


def _truncate_target(target: str) -> str:
    if len(target) <= _MAX_LABEL_TARGET_CHARS:
        return target
    return "…" + target[-(_MAX_LABEL_TARGET_CHARS - 1) :]


def _tool_call_targets(messages: Sequence[LLMMessage]) -> dict[str, str]:
    """Map tool_call_id -> grouping target, read from the calling assistant."""
    targets: dict[str, str] = {}
    for message in messages:
        for call in message.tool_calls or []:
            if call.id is None or call.function is None:
                continue
            targets[call.id] = _group_target(
                _target_from_arguments(call.function.arguments)
            )
    return targets


def _tool_call_names(messages: Sequence[LLMMessage]) -> dict[str, str]:
    names: dict[str, str] = {}
    for message in messages:
        for call in message.tool_calls or []:
            if call.id is not None and call.function is not None and call.function.name:
                names[call.id] = call.function.name
    return names


def _is_compaction_summary(message: LLMMessage, summary_prefix: str) -> bool:
    content = message.content or ""
    if message.role != Role.user or not message.injected:
        return False
    return "<compaction_summary>" in content or (
        bool(summary_prefix) and content.startswith(summary_prefix)
    )


def _tool_group_label(tool_name: str, target: str, count: int) -> str:
    label = tool_name
    if count > 1:
        label += f" × {count}"
    if target:
        label += f" — {_truncate_target(target)}"
    return label


def _build_tool_items(messages: Sequence[LLMMessage]) -> list[ContextItem]:
    """One item per (tool, target) group, ordered by first appearance."""
    names = _tool_call_names(messages)
    targets = _tool_call_targets(messages)

    grouped: dict[tuple[str, str], list[int]] = {}
    order: list[tuple[str, str]] = []
    for index, message in enumerate(messages):
        if message.role != Role.tool:
            continue
        call_id = message.tool_call_id or ""
        tool_name = message.name or names.get(call_id) or "tool"
        key = (tool_name, targets.get(call_id, ""))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(index)

    items: list[ContextItem] = []
    for slot, key in enumerate(order):
        tool_name, target = key
        indices = grouped[key]
        tokens = sum(message_tokens(messages[i]) for i in indices)
        first = messages[indices[0]]
        items.append(
            ContextItem(
                id=f"tool-{slot}",
                kind="tool_result",
                label=_tool_group_label(tool_name, target, len(indices)),
                tokens=tokens,
                message_indices=tuple(indices),
                message_keys=tuple(message_key(i, messages[i]) for i in indices),
                preview=_preview(first.content or ""),
                target=target,
            )
        )
    return items


def _build_message_items(
    messages: Sequence[LLMMessage], summary_prefix: str
) -> list[ContextItem]:
    """Items for everything that is not a tool result."""
    items: list[ContextItem] = []
    for index, message in enumerate(messages):
        if message.role == Role.tool:
            continue

        tokens = message_tokens(message)
        content = message.content or ""

        if message.role == Role.system:
            kind: ItemKind = "system_prompt"
            label = "System prompt"
        elif _is_compaction_summary(message, summary_prefix):
            kind = "compaction_summary"
            label = "Previous compaction summary"
        elif message.role == Role.user:
            kind = "user_message"
            label = "Injected context" if message.injected else "Your message"
        else:
            kind = "assistant"
            call_count = len(message.tool_calls or [])
            label = (
                f"Assistant reply (+{call_count} tool call"
                f"{'s' if call_count > 1 else ''})"
                if call_count
                else "Assistant reply"
            )

        if tokens == 0 and not content:
            continue

        items.append(
            ContextItem(
                id=f"msg-{index}",
                kind=kind,
                label=label,
                tokens=tokens,
                message_indices=(index,),
                message_keys=(message_key(index, message),),
                preview=_preview(content),
            )
        )
    return items


def build_breakdown(
    messages: Sequence[LLMMessage], *, summary_prefix: str = ""
) -> ContextBreakdown:
    """Decompose ``messages`` into weighted, triageable context items.

    Tool results are grouped by (tool, target) because they dominate the token
    budget and are only meaningful in aggregate; everything else stays
    per-message so the user can preserve a specific turn verbatim.
    """
    if not messages:
        return ContextBreakdown()

    items = _build_message_items(messages, summary_prefix)
    items.extend(_build_tool_items(messages))
    items.sort(key=lambda item: item.message_indices[0])

    kind_totals: dict[ItemKind, int] = {}
    for item in items:
        kind_totals[item.kind] = kind_totals.get(item.kind, 0) + item.tokens

    return ContextBreakdown(
        items=tuple(items),
        total_tokens=sum(item.tokens for item in items),
        message_count=len(messages),
        kind_totals=kind_totals,
    )
