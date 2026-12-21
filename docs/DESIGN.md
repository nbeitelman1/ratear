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

Design adopted Dec 21, 2026. v7 ships in this repo as three preset notebooks — **Large / Normal / Turbo** (`notebooks/ratear-v7-*.ipynb`, one pipeline, `V7_TIER` preset per file) — alongside the v6 single-pass champion. The blind judge exam gate is folded into the notebooks as Step 9; the author's exam set itself stays private (see above). v7.1 (same day) added the Needs review index to the Large/Normal transcript headers.
