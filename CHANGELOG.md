# Changelog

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
