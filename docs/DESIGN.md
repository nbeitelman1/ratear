# RatEar v7 Design — Two-Pass Transcription with a Literacy Judge

Design adopted December 21, 2026, after three gold hand-checks against the v6 champion (challenger comparison 7–2 champion; Cohere coverage 9–1; Cohere word accuracy 6–3; Nemotron speakers 0–3, overlap 3/3).

## The pipeline

1. **Pass 1 — the champion** (Whisper large-v3 + pyannote + wav2vec2 + ECAPA): words, speakers, timing, names. This is the skeleton and the default truth.
2. **Pass 2 — Cohere**: words + its own timing, same audio.
3. **The literacy test (the judge) — a hybrid path**: line the two transcripts up. Most of the time the engines are saying the same thing — each just garbles a different part. The judge does NOT pick a winner per stretch; it builds the best version from both, taking the parts each engine got right, and makes it make sense. Proof case from the graded packet: one stretch where the champion held the first half of a fumbled sentence and Cohere held the corrected second half — the speaker had said *both* halves in sequence. Neither version alone was right; the hybrid is.
4. **Cohere-only stretches** (where Pass 1 heard nothing) get inserted, with the speaker supplied by the splitter and a flag until the voice matcher confirms the name.
5. **Output**: one transcript, plus a judge's log — every stretch the judge rebuilt, showing what came from which engine, so the decisions stay auditable.

## The three tiers

- **Large** — the full pipeline above: both passes, the judge over every disagreement, Nemotron overlap detection layered on. It takes longer — two passes plus the judge.
- **Normal** — Pass 1, plus Cohere run only over the stretches where Pass 1 produced nothing (gap-fill), with the judge reviewing just those inserted stretches. Overlap flags stay on.
- **Turbo** — one pass only: Cohere words + pyannote speakers + ECAPA naming. No second pass, no judge, no overlap detection. The speed tier.

## Hard rules for the judge

- **Recombine, never invent.** The hybrid may only be assembled from words the two engines actually produced (plus the champion's structure, speakers, and timing as the spine). "Make it make sense" means selecting and ordering heard words using context — not composing new ones. A judge that can free-write will eventually hallucinate a fluent lie.
- **The champion is the spine.** Its speakers, timing, and segment structure govern; Cohere's wording and coverage graft onto it where they make better sense.
- **Negations and proper names are escalated, never blended.** A negation can't be hybridized — didn't vs did is binary. Any disagreement touching didn't/did/not/never or a name gets flagged for a human (or held to the strictest standard) — the champion has flipped a negation twice on the same stretch of tape across two separate gold checks, and a flipped negation is the most dangerous error class in the system.
- **Fluency is not evidence.** A smoother sentence is not a truer one; the judge must weigh conversational context, not just grammar.

## Validation before trust (the exam)

The author's gold-check packets hold ~35 human-graded disagreements (challenger comparison 13, Cohere coverage 10, Nemotron 7 + 3 overlap, word accuracy 12). Before the judge is trusted live, it can run blind over graded stretches — two versions + context, no verdicts shown — scored against the human's rulings and the actual words recorded. That exam set is built from private graded clips and is **not published**: neither the file nor its contents ship in this repo. The gate ships in the v7 notebooks instead (Step 9 documents the exam-file format for building your own). With no exam file supplied, the notebook warns and the judge runs without an exam score; `"exam_required": True` in the config cell restores fail-closed behaviour (flag-only mode until an exam is present and passed).

The exam's role is deliberately **narrow**: it validates the judge — whether its hybrids deserve trust. It does not compare the engines against each other, and it should not be cited as an engine benchmark. Engine comparison belongs to the blind packet builder (below), which creates fresh graded items from the audio side instead of re-using the exam's.

## Third-engine triangulation (v7.2, Large)

Two engines cannot vote: on a disagreement there is no majority, only a judge call. v7.2 adds a third signal exactly where it matters. A CTC wav2vec2 model — a deliberately different architecture from both the Whisper champion and the seq2seq challenger — re-hears **only** the disagreement windows and the challenger-only (insert) regions, at a fraction of a full pass's cost. Its text is fed to the judge as a tie-breaking Version C for those windows and recorded in the judge's log. Its words join the allowed recombine word-stock **only within those windows** (the judge is only ever called per window, so the scoping is structural). The hard rules are unchanged: the recombine-only guard still rejects any hybrid using words no engine produced, and a hybrid still may not alter the champion's negation profile. Switch: `THIRD_ENGINE` (Step 4), default on for Large, off for Normal/Turbo.

## The silent-drop tripwire (v7.2, all tiers)

The coverage gold check (9–1) proved the champion's worst habit: dropping whole stretches of speech *silently*. v7.2 checks for it mechanically on every run and every tier: after transcription, any diarizer speech segment of 2.0 s or longer that contains no transcript words becomes a **possible silent drop** entry in the Needs review index, with its timestamp. It is the diarizer-vs-transcript cross-check, codified: if the splitter heard a voice and no words landed, a human should listen. Turbo gets the tripwire too — it has the diarizer and the words, so it needs no judge to run the check.

## Run stats (v7.2, all tiers)

"How does each model do alone vs combined?" is now answered on every run instead of in hand-built packets. Each run writes a stats block into the transcript header and a `<name>_stats.json` sidecar: per-engine segment and word counts, words unique to each engine (normalized-token multiset differences, so formatting differences don't masquerade as content), combined totals, judge-rebuilt line count, escalation count, third-engine invocation count (Large), and the tripwire count.

## Blind packets (v7.2, optional)

Gold checks picked from engine disagreements measure "who is right when they fight," not overall accuracy — the sampling is biased toward stretches where at least one engine already struggled. The blind packet builder (`MAKE_BLIND_PACKET`, Step 4) builds the cleaner set: after a run it samples segments from the **audio side** — at random, with overlap regions weighted, plus the stretches where the engines fought — and emits `<name>_blind-packet.md` with **all engine outputs withheld** (timestamps and a blank "actual heard" line only), plus a separate `<name>_blind-packet-key.json` mapping each item to the engine outputs. The grader listens first and writes what they hear; only then does the key come out. That is how new unbiased grading items are made — and it is a different instrument from the judge exam above, which re-uses already-graded items to validate the judge.

## The Needs review index (v7.1)

Flags that live only in a sidecar log don't get read. Since v7.1, every Large/Normal transcript opens with a **Needs review** index in the `.txt` header, so the reading copy itself shows which lines are load-bearing:

- **ESCALATED** lines first — disagreements the judge was not allowed to settle: anything touching a negation or a proper name, and every disagreement in flag-only mode. These need a human ear.
- **Cohere inserts** next — real speech only the second engine heard, inserted after judge review. The words are checked; the speaker attribution may still be the diarizer's best guess (see the weak link below).
- **Judge-rebuilt** lines last — disagreements where the judge applied a hybrid. Probably right; worth a glance on anything that matters.

Each entry carries its `[start --> end]` timestamp and a snippet of the final text. When nothing was flagged, the header says so in one line. The judge's log remains the full audit trail behind the index — both engines' versions side by side, with the reason for every decision: the index is the summary you see while reading, the log is the evidence. Turbo has no judge and no log, so it carries no index.

Adopted from a suggestion in a launch-day design discussion (Dec 21, 2026): a visible "needs review" marker in the reading copy matters more than a perfect automated verdict.

## Known weak link

Speaker names for inserted Cohere-only stretches: if the splitter also missed the stretch, the name is a best guess and stays flagged until voice-matched.

## Status

Design adopted Dec 21, 2026. v7 ships in this repo as three preset notebooks — **Large / Normal / Turbo** (`notebooks/ratear-v7-*.ipynb`, one pipeline, `V7_TIER` preset per file) — alongside the v6 single-pass champion. The blind judge exam gate is folded into the notebooks as Step 9; the author's exam set itself stays private (see above). v7.1 (same day) added the Needs review index to the Large/Normal transcript headers. v7.2 (Dec 22, 2026) added third-engine triangulation (Large), the silent-drop tripwire and run stats (all tiers), and the blind packet builder, all from launch-week community feedback.
