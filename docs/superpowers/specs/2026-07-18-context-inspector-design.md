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

`/context` opens a bottom-panel screen with three layers, top to bottom,
mirroring how the user actually decides:

**Goal — "is this what you're doing?".** The triage call also infers the
session goal (one sentence, constraints included) and the screen shows it back
as a question: `Vibe: is your goal — "…"?`. `g` opens an inline editor; a
user-stated goal outranks the inferred one and is passed to the summarizer as
an instruction ("organize the summary around this goal"). Everything below is
judged against that goal.

**Recommendations from Vibe — the two aggregate moves.** The proposal's
per-item actions are bundled into two one-line recommendations, each with the
tokens it frees:

- `[x] Summarize — fold N items into the summary   -X tokens`
- `[x] Remove — M items (duplicate, obsolete, reproducible)   -Y tokens`

`Space` accepts or declines a bundle wholesale. Declining steps one level of
caution up: a declined *remove* demotes to summarize, a declined *summarize*
promotes to verbatim. Overriding a single item below turns the bundle's mark
into `[~]`. The remove line names its justification with the words the model
was asked to prefer — duplicate, obsolete, reproducible — because the user
decides from that one word.

**Customization — "what do YOU want to remove?".** The per-item layer,
grouped as the user thinks of the material: **Files** (tool results targeting
a path), **Ideas**, **Tools** (other tool output). Messages are deliberately
absent — the conversation is what the summary is made of, so triaging it line
by line invites the user to gut their own thread; it stays covered by the
Summarize bundle. Every row is a removal checkbox carrying its own token delta
(`[ ] -1.2k tokens  read_file × 3 — vibe/core/`), so the cost of a click is
visible before it happens. `k`/`s`/`d`
still set keep/summarize/drop directly for finer control; `[x]` on an idea
means it is not carried forward.

Ideas keep their earlier semantics: a kept idea is copied into the envelope
verbatim *and* named in the summarizer's instructions — the verbatim copy is
the guarantee, the instruction only improves the prose around it. Three
actions per item:

| Action | Meaning | Enforcement |
|---|---|---|
| `verbatim` | preserved byte for byte | copied into the envelope, never summarized |
| `summarize` | folded into the summary | today's behaviour |
| `purge` | dropped without being read | removed from the snapshot before the summarizer sees it |

The guarantee is mechanical, not a prompt: `verbatim` material is copied, and
`purge`d material never reaches the model.

**Reversibility.** Applying is not a one-way door. `AgentLoop.compact()`
snapshots the history it is about to replace; `/context undo` restores it,
splicing back any turns appended after the compaction (the envelope occupies
slots 0–1, so everything past index 1 is new work and survives the undo). The
snapshot is only stored when compaction actually succeeded, covers `/compact`
and auto-compaction too, and is held in memory for the life of the session.
The post-compaction session id is kept — only the messages travel back.

**Saving the compacted context to `CONTEXT.md`.** The footer carries one
optional checkbox, toggled with `c` and off by default:

```
  [ ] (Optional) do you want to move the compressed context to CONTEXT.md file?
```

It stays in the footer rather than joining the customization rows because
there `[x]` means *removed*; a row where the mark meant *saved* would invert
its sense beside rows where it does not. When it is on, the compaction summary
— the actual compressed context, which `AgentLoop.compact()` already returns —
is appended to `CONTEXT.md` in the working directory under a timestamped
`## Compacted …` heading, together with the confirmed goal and the kept ideas.

Appending, never rewriting: the file doubles as a running log across
compactions and anything the user hand-wrote in it survives. The write happens
only after compaction succeeds, and a failed write (read-only directory, bad
permissions) is reported without disturbing the compaction, which has already
landed.

**Screen frame and submission.** The screen opens with `BEFORE: ~Xk tokens in
context` and closes with `After compaction: ~X → ~Y tokens (kept A, removed
B)` — the number being shrunk first, the projected outcome last, choices in
between. Everything in between is one arrow-navigable list: recommendation
bundles, files, ideas, tools, the CONTEXT.md checkbox, and a final `▶ Submit`
row. `Enter`, `Space`, or a mouse click toggles the row under the cursor;
nothing commits until the Submit row is activated, which applies every choice
— triage actions, kept ideas, goal, and the CONTEXT.md save — at once. There
is deliberately no Enter-anywhere-applies shortcut: Enter is selection, Submit
is the only commit. The Submit label echoes the CONTEXT.md state (`… + save
CONTEXT.md`) so the commit's full effect is readable on the line itself.

**Bounded proposal.** The triage request must resolve while the user watches:
the digest is capped at 6k tokens, the model is told to list only items whose
action differs from the defaults (omission = default), and ideas are capped at
4 — in the prompt and again in the parser. The reply size was the real driver
of the old 45s timeouts (the backend was still generating when the deadline
hit). The 90s budget is now split into two attempts (the Mistral SDK retries
429s internally with backoff, so one long deadline just died mid-backoff);
the second attempt halves the digest.

**Suggestions are guaranteed.** When every model attempt fails, an offline
heuristic proposal stands in — mechanical rules over the breakdown: file-read
tool results are proposed for removal (*reproducible* — re-readable from
disk), repeated calls to the same tool/target (*duplicate*), and lone bulk
output over 1k tokens (*obsolete*). Ideas prefer numbered points stated in
the conversation ("1. …, 2. …, 3. …" enumerations are the ideas), falling
back to the user's own recent requests ("You asked: …"), capped at 4 either
way; the goal falls back to the opening request.

**The status-bar counter never lies at 0.** Compaction (and undo) used to
zero `stats.context_tokens` until the next API call reported real usage —
reading as "0/200k (0%)" right after a compaction visibly kept material. Both
paths now set an `approx_token_count` estimate of the live message list,
replaced by real usage on the next turn.
The proposal keeps `failed=True` so the status line says the model was
unavailable, but the screen renders recommendations and ideas exactly as if a
proposal had arrived — the inspector never opens empty-handed.

## Architecture

`vibe/core/context_inspector/` — no UI dependency:

- `breakdown.py` — `build_breakdown(messages)` groups the conversation into
  weighted items. Tool results group by `(tool, target)` (paths collapse to
  their parent directory, commands to their first word) because they dominate
  the budget and only matter in aggregate. Pure arithmetic, no model call, so
  the screen renders instantly.
- `triage.py` — `propose_triage()` makes one secondary model call through the
  injected `CompletionFn` (so usage is accounted) and returns the inferred
  goal, per-item actions, and one-line reasons. Goal, items, and ideas parse
  independently — a malformed block costs only itself. Every failure path —
  exception, malformed JSON, unknown id, unknown action — degrades to
  `DEFAULT_ACTIONS`. It never raises.
- `apply.py` — `build_plan()` turns actions, kept ideas, and the confirmed
  goal into a `TriagePlan`; `apply_purge()` produces the trimmed snapshot.
- `context_file.py` — `render_section()` builds the Markdown for one
  compaction and `append_section()` writes it to `CONTEXT.md`. The timestamp is
  a parameter rather than read from the clock, so the rendering is a pure
  function and its tests assert on exact output.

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
  touching history, applying a drop removes that material, and `/context undo`
  brings the compacted history back (with a clean "nothing to undo" path).

## Not in scope

Automatic opening at a threshold (a notification at 80% was considered and
deferred), restoring stats on resume (#712), and the misleading gauge
denominator. The mechanical purge stage does, however, address the root cause
of #707 as a side effect.
