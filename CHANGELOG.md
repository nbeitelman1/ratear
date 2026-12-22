# Changelog

## v7.2 — 2026-12-22 — Triangulation, tripwire, run stats, blind packets

Four additions, all from launch-week community feedback:

- **Third-engine triangulation (Large).** A third engine with a deliberately different architecture — a CTC wav2vec2 model — re-hears *only* the windows where the champion and Cohere disagree, plus the stretches only Cohere heard. Its text goes to the judge as a tie-breaking third signal for those windows and is recorded in the judge's log; its words join the allowed recombine word-stock **only within those windows**. The recombine-only guard and the negation-escalation rule are unchanged, and the champion's negation profile still cannot be altered by any hybrid. On by default on Large (`THIRD_ENGINE` in Step 4), off on Normal/Turbo.
- **Silent-drop tripwire (all tiers, Turbo included).** After transcription, the diarizer's speech is cross-checked against the finished transcript: any speech segment of 2.0 s or longer that contains no transcript words is listed in the Needs review index as a **possible silent drop**, with its timestamp. The champion's worst failure mode is now checked mechanically on every run, not just where a second engine happens to look.
- **Run report (all tiers).** Every run writes the "each model alone vs combined" numbers into the transcript header and a `<name>_stats.json` sidecar: per-engine segment and word counts, words unique to each engine, combined totals, judge-rebuilt lines, escalations, third-engine invocations, and the tripwire count.
- **Blind packet builder (optional, all tiers).** With `MAKE_BLIND_PACKET` on (Step 4), each finished file also emits `<name>_blind-packet.md` — segments sampled from the audio side (random, plus overlap-weighted, plus the stretches where the engines fought) with **all engine outputs withheld** — and a separate `<name>_blind-packet-key.json` mapping each item back to the engine outputs. Purpose: unbiased hand-grading sets for comparing *engines*, graded by ear before any transcript is seen. This is deliberately distinct from the judge exam, whose role is now stated narrowly in the docs: the exam validates **the judge** against already-graded items; it does not compare engines.
- **Credit:** built from suggestions in the launch-week discussion threads; adopted the next day.
- **Unchanged:** the judge's hard rules, the exam gate, tier structure, and all v7.1 behaviour. No language or translation features were added.

## v7.1 — 2026-12-21 — Needs review index

- **Needs review index in the reading copy.** Large/Normal `.txt` transcripts now open with a "Needs review" index: **escalations first** (negation/name disagreements and flag-only lines the judge was not allowed to settle), then **Cohere inserts** (speech only the second engine heard), then **judge-rebuilt lines** — each with its `[start --> end]` timestamp and a snippet of the final text. When nothing was flagged, the header says so in one line.
- **Why:** flags that live only in a sidecar log don't get read. The transcript itself should show which of its lines are load-bearing; the judge's log remains the full audit trail behind the index (both engines' versions, and the reason for every decision).
- **Credit:** suggested in a launch-day design discussion; adopted the same day.
- **Unchanged:** the judge's rules (recombine, never invent; negations and names escalated, never blended), the blind exam gate, the three tiers, and all output formats. Turbo has no judge and no log, so it carries no index.

## v7.0 — 2026-12-21 — First public release

- **Two-pass pipeline with a literacy judge:** Whisper large-v3 champion (WhisperX + pyannote + wav2vec2 + ECAPA voiceprint naming) as the spine, an independent Cohere Transcribe pass, and a judge that builds hybrids from heard words only — negations and proper names escalated to a human, never blended.
- **Three tiers, one switch:** Large (full second pass + judge over every disagreement + Nemotron 3 overlap alarm + judge exam gate), Normal (Cohere gap-fill only + judge reviews the inserts), Turbo (one Cohere pass, no judge).
- **Judge exam gate:** the judge can sit a blind exam over human-graded disagreement clips before it is trusted; the author's exam set is private and not shipped — the gate and the file format are.
- **v6 notebook included:** the single-pass champion stack v7 builds on.
- Design rationale and gold hand-check numbers in the README and `docs/DESIGN.md`.
