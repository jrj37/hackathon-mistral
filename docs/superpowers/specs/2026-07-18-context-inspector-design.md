# Context Inspector — guided compaction

Date: 2026-07-18
Status: implemented on `context-branch`

## Problem

Vibe already auto-compacts (`CompactionManager`, `AutoCompactMiddleware`,
reactive recovery on `ContextTooLongError`). What it does not have is any way
to *see* what fills the context or to *decide* what survives compaction. The
user is a passenger: the summarizer reads everything, paraphrases everything,
and the plan that started the session can drift away over successive
compactions (issue #692).

Two consequences fall out of that gap:

- Bulk tool output is paid for twice — once to send it to the summarizer, once
  to keep its paraphrase. When the session is already over the limit, `/compact`
  can fail outright (issue #707).
- Nothing is guaranteed. Instructions to the summarizer are requests, not
  contracts.

## Approach

`/context` opens a bottom-panel screen with two sections, answering two
different questions.

**Ideas — "what must survive".** Mistral extracts the decisions, plans,
constraints, and proposed improvements the conversation produced, each written
as a self-contained sentence. The user multi-selects which ones to carry
forward (`Space` toggles, `a`/`n` select all or none). A kept idea is copied
into the envelope verbatim *and* named in the summarizer's instructions — the
verbatim copy is the guarantee, the instruction only improves the prose around
it.

Structural rows alone turned out to be too thin in practice: "Your message",
"Assistant reply" tells the user nothing about what they would lose. Ideas
restore the semantic layer.

**Items — "where did the tokens go".** The structural breakdown, where bulk
tool output gets dropped. Three actions per item:

| Action | Meaning | Enforcement |
|---|---|---|
| `verbatim` | preserved byte for byte | copied into the envelope, never summarized |
| `summarize` | folded into the summary | today's behaviour |
| `purge` | dropped without being read | removed from the snapshot before the summarizer sees it |

The guarantee is mechanical, not a prompt: `verbatim` material is copied, and
`purge`d material never reaches the model.

## Architecture

`vibe/core/context_inspector/` — no UI dependency:

- `breakdown.py` — `build_breakdown(messages)` groups the conversation into
  weighted items. Tool results group by `(tool, target)` (paths collapse to
  their parent directory, commands to their first word) because they dominate
  the budget and only matter in aggregate. Pure arithmetic, no model call, so
  the screen renders instantly.
- `triage.py` — `propose_triage()` makes one secondary model call through the
  injected `CompletionFn` (so usage is accounted) and returns per-item actions
  plus one-line reasons. Every failure path — exception, malformed JSON, unknown
  id, unknown action — degrades to `DEFAULT_ACTIONS`. It never raises.
- `apply.py` — `build_plan()` turns actions into a `TriagePlan`;
  `apply_purge()` produces the trimmed snapshot.

`CompactionManager.compact()` gains `purge_keys` and `preserve_messages`, both
defaulting to empty — with no arguments the behaviour is byte-identical to
before, which is covered by a regression test.

### Two decisions worth recording

**Purges travel by stable key, not by index.** `compact()` calls
`_clean_message_history()`, which *inserts* synthetic tool replies. Any index
captured while the inspector was open would address the wrong message by the
time the purge runs. `message_key()` uses `message_id`, falling back to
`tool_call_id`.

**Purged tool results keep their slot with a placeholder.** Dropping a tool
result would orphan its `tool_call` and the API rejects the pair. Tool messages
and assistants carrying tool calls are stubbed; everything else is omitted.

**The projection scales with what is summarized.** A fixed summary estimate
made the footer read `~8.9k → ~9.1k tokens (dropped 1.1k)` — dropping material
appeared to *grow* the context, because the system prompt dominated and the
estimate never moved. `estimated_summary_tokens()` now scales with
`summarized_tokens` (a tenth, floored and capped), so the figure responds to
the user's choices.

**Ideas and items parse independently.** A malformed `items` block must not
cost the user their ideas, and vice versa — each degrades on its own.

## Error handling

The screen never blocks. The breakdown is on screen before the proposal is
requested; if the proposal is slow, fails, or returns garbage, the defaults
(user messages `verbatim`, everything else `summarize` — i.e. today's
behaviour) remain and a one-line status says so. Cancelling mutates nothing.
A failure during compaction leaves the live `MessageList` untouched, since the
manager only mutates it on the final `reset()`.

## Testing

- `tests/core/context_inspector/` — grouping, tolerant parsing, plan building,
  and a regression test for the index-shift bug.
- `tests/core/compaction/test_compaction_triage.py` — purged material never
  reaches the summarizer, tool-call pairing survives, preserved text lands
  verbatim, and defaults match untriaged compaction.
- `tests/cli/textual_ui/test_context_inspector_app.py` — widget rendering and
  keyboard interaction.
- `tests/cli/textual_ui/test_context_command_e2e.py` — drives the real app:
  types `/context`, asserts the inspector opens, Escape dismisses it without
  touching history, and applying a drop removes that material.

## Not in scope

Automatic opening at a threshold (a notification at 80% was considered and
deferred), restoring stats on resume (#712), and the misleading gauge
denominator. The mechanical purge stage does, however, address the root cause
of #707 as a side effect.
