<p align="center">
  <img src="assets/ratear-icon.png" alt="RatEar" width="160">
</p>

<h1 align="center">RatEar</h1>

<p align="center"><strong>Two-pass transcription with a literacy judge — because one engine hears the words, and it takes a second pair of ears to catch what it missed.</strong></p>

<p align="center">
  <em>Created by Nathan Beitelman · MIT License</em>
</p>

---

## What RatEar does

RatEar turns long-form audio — meetings, calls, field recordings, voice memos — into accurate, speaker-labelled, line-exact transcripts on a free Google Colab GPU.

A single transcription engine, however good, fails in characteristic ways: it **silently drops whole stretches** of speech, it **flips negations** ("didn't" comes out as "did"), and it garbles a different part of every sentence than a second engine would. RatEar's answer is not a bigger model. It is a second pass and an editor:

1. **Pass 1 — the champion.** Whisper **large-v3** (via WhisperX) for words, **pyannote** for speaker diarization, **wav2vec2** for word-level timing, and **SpeechBrain ECAPA** voiceprints to put real names on voices. This pass is the spine: speakers, timing, and structure.
2. **Pass 2 — the challenger.** **Cohere Transcribe** hears the same audio independently. It is a different architecture with different blind spots — where the champion heard nothing, it often heard everything.
3. **The literacy judge.** The two transcripts are aligned. Where they agree, nobody touches anything. Where they disagree, a judge builds a **hybrid** from the parts each engine got right and makes it make sense — under hard rules (below).

RatEar also detects background music (Shazam fingerprinting) and replaces garbled lyric lines with `[Music: "Title" — Artist]` markers, flags overlapping speech — and, when the overlapping voice is identified, names it: `[+ NAME also speaking]`.

## The v7 tiers

v7 ships as one pipeline with three gears. Pick per job: accuracy, balance, or speed.

| Tier | Passes | Judge | Overlap detection | Use it for |
|---|---|---|---|---|
| **Large** | Champion + full Cohere pass | Hybrid judge over **every** disagreement | Nemotron 3 diarizer as an overlap alarm | The record copy. Slowest, most accurate. |
| **Normal** | Champion + Cohere **gap-fill only** (runs only where the champion produced nothing) | Judge reviews just the inserted stretches | On | Everyday work: kills the silent-drop problem at near-v6 speed. |
| **Turbo** | Cohere only, + pyannote speakers + ECAPA naming | None | Off | Drafts and triage. One pass, minutes per tape. |

All three v7 tiers ship in this repo as preset notebooks (`notebooks/ratear-v7-large.ipynb`, `ratear-v7-normal.ipynb`, `ratear-v7-turbo.ipynb` — one pipeline, `V7_TIER` preset per file). **v6** (`notebooks/ratear-v6.ipynb`) is the single-pass champion stack v7 builds on, and still the right choice for a single-pass run.

**New in v7.2** (from launch-week community feedback): on **Large**, a third engine — a CTC wav2vec2 model, a deliberately different architecture — re-hears *only* the windows where the two passes disagree and gives the judge a tie-breaking third signal there. On **all tiers**, a **silent-drop tripwire** cross-checks the diarizer against the finished transcript (speech with no words in it gets flagged in the transcript), every run writes a **run-stats** block and sidecar (each engine alone vs combined), and an optional **blind packet builder** emits listen-first grading packets for unbiased engine comparisons.

## The literacy judge's rules

The judge is a language model with a short leash:

- **Recombine, never invent.** A hybrid may only be assembled from words the two engines actually produced. "Make it make sense" means selecting and ordering *heard* words using context — never composing new ones. A judge that can free-write will eventually hallucinate a fluent lie.
- **The champion is the spine.** Its speakers, timing, and segment structure govern; the second pass's wording and coverage graft on where they make better sense.
- **Negations and proper names are escalated, never blended.** *Didn't* vs *did* is binary — there is no hybrid of those. Disagreements touching a negation or a name are flagged for a human, not silently resolved.
- **Fluency is not evidence.** A smoother sentence is not a truer one; the judge weighs conversational context, not just grammar.
- **Every decision is logged.** The output includes a judge's log: each rebuilt stretch, showing what came from which engine.
- **The reading copy flags its own load-bearing lines.** *(v7.1)* Every Large/Normal transcript opens with a **Needs review** index — escalations first, then Cohere inserts, then judge-rebuilt lines, each with its timestamp and a snippet — so the lines a human should check are visible where the transcript is actually read, not only in the log. Suggested in a launch-day design discussion and adopted the same day.
- **A third signal where it matters.** *(v7.2, Large)* Two engines can't vote. A CTC third engine re-hears only the disagreement windows; its words join the recombine stock only inside those windows, and the negation rule still binds.
- **Silent drops are checked, not hoped away.** *(v7.2, all tiers)* Any diarizer speech segment of 2 s or longer with no transcript words in it lands in the Needs review index as a possible silent drop.

## How we know it works: gold hand-checks

RatEar's design decisions come from **gold hand-checks**: short clips where two engines disagreed, graded by a human who was present for the original conversation — *engine A, engine B, both wrong, or can't tell* — with the actual words recorded. No benchmark dataset, no synthetic audio: real recordings, real disagreements, human verdicts.

Results that shaped v7 (anonymized; clips and graders are private):

- **Coverage check:** the second engine's extra coverage was real speech the champion had silently dropped — **9–1** in the challenger's favor.
- **Word-accuracy check:** on stretches both engines covered but worded differently — **6–3** for the challenger, 3 both wrong.
- **Speaker check:** the champion's diarizer won head-to-head **3–0**; a dedicated overlap detector called all 3 test overlaps correctly, earning the "overlap alarm" role in Large/Normal.
- **The negation finding:** the champion flipped a negation twice on the same stretch of tape across two separate checks — the reason negations are escalated to a human in the judge's rules.

Before the v7 judge is trusted on live audio, it can sit a **blind exam**: it runs over already-graded disagreement clips with no verdicts shown, and its hybrids are scored against what the human said was actually said. The author's exam set is built from private graded clips and is **not published** — neither the file nor its contents ship in this repo. The gate ships instead: supply your own exam file (format documented in Step 9 of the v7 notebooks) and a judge that can't pass it drops the run to flag-only mode. With no exam file, the notebook warns clearly and the judge runs without an exam score, so a first run never hard-fails; set `"exam_required": True` in the config cell to fail closed.

The exam's job is narrow: it validates **the judge**, not the engines. For engine comparisons, v7.2's **blind packet builder** (`MAKE_BLIND_PACKET` in Step 4) samples segments from the audio side — random plus overlap-weighted — and emits a packet with all engine outputs withheld, plus a separate grading key: listen first, write what you hear, then score. And every run now reports the alone-vs-combined numbers itself, in the transcript header and a `<name>_stats.json` sidecar.

## Architecture

```
 audio (Drive input folder)
        │
        ▼
 ┌─────────────┐   words · speakers · word timing · voiceprint names
 │  PASS 1     │ ───────────────────────────────────────────────►  spine
 │  champion   │
 └─────────────┘
        │                      ┌─────────────┐
        └─────────────────────►│  PASS 2     │  independent words + timing
                               │  Cohere     │
                               └──────┬──────┘
                                      ▼
                          align ──► disagreements only
                                      ▼
                        ┌──────────────────────────┐
                        │  LITERACY JUDGE (hybrid) │  recombine, never invent
                        │  + Nemotron overlap alarm│  negations/names → human
                        └────────────┬─────────────┘
                                     ▼
              .txt (line-exact) · .json (full result) · .srt · judge's log
```

Supporting pieces: per-stage ETA tracking that learns rates per GPU, chunked transcription with per-chunk resume (a dropped Colab session restarts mid-file, not from zero), per-segment confidence flagging, and a music pass that can run on its own against existing transcripts.

## Quickstart (Google Colab)

1. Pick a notebook and open it in Google Colab: `notebooks/ratear-v7-large.ipynb` (the record copy), `ratear-v7-normal.ipynb` (everyday), `ratear-v7-turbo.ipynb` (drafts), or `ratear-v6.ipynb` (single-pass champion).
2. Make a free [Hugging Face](https://huggingface.co) account and accept the model terms on both pyannote pages (`pyannote/speaker-diarization-community-1`, `pyannote/segmentation-3.0`) — diarization will not download without this.
3. Create a Hugging Face **Read** token and add it in Colab as a secret named `HF_TOKEN` (key icon in the left sidebar, notebook access ON).
4. Set the runtime to a GPU: **Runtime → Change runtime type**. v7 **Large** (and Normal, whose judge still loads) wants an **A100-class GPU** — the ASR passes free the card, then the 32B-class judge loads in 4-bit (~20 GB; the checkpoint download itself is ~65 GB, see the JUDGE_MODEL note in the notebook if that is too slow for your session). v7 Turbo and v6 run on a **T4 GPU** (L4/A100 on Colab Pro are faster).
5. Fill in the **Step 0 — Configure** cell: your Drive input/output folders (defaults: **RatEar Input** / **RatEar Output**) and your own vocabulary hints (names and terms from your recordings — they bias spelling only). The shipped values are generic examples.
6. Put audio in your input folder and **Runtime → Run all**.

First run downloads the models (v6/Turbo: a few GB; Large/Normal: Whisper + Cohere + the judge checkpoint — see above). After that, an hour of audio transcribes in a few minutes on a T4 for v6/Turbo; Large takes longer by design — two passes plus a judge call per disagreement.

## Outputs

- **`.txt`** — the transcript: one line per segment, exact `[hh:mm:ss.mmm --> hh:mm:ss.mmm]` timestamps, speaker names where voice-matched, `[low confidence]`, overlap, and music markers inline. Large/Normal transcripts open with the **Needs review** index (escalations, possible silent drops, Cohere inserts, judge-rebuilt lines) and a **run-stats** block before the first line of speech; Turbo carries the stats block and any silent-drop flags.
- **`.json`** — the full machine-readable result, including per-word timestamps, confidence values, and overlap regions.
- **`.srt`** — subtitles.
- **Judge's log** (v7) — every stretch the judge rebuilt, and what came from which engine (including the third engine's hearing, where it ran).
- **`<name>_stats.json`** (v7.2) — the run report: per-engine vs combined counts, judge rebuilds, escalations, third-engine windows, silent-drop tripwires.
- **Blind packet + key** (v7.2, optional) — `<name>_blind-packet.md` (listen-first grading packet, engine outputs withheld) and `<name>_blind-packet-key.json` (the answers, kept separate until the packet is filled in).

## Requirements

- A Google account (Drive + Colab) and a Hugging Face account with a read token.
- A Colab GPU runtime (T4 minimum; L4/A100 recommended for Large).
- Python packages are installed by the notebooks themselves (WhisperX, SpeechBrain, pyannote, ShazamIO; v7 adds Cohere Transcribe and the Nemotron diarizer).
- Your audio never leaves your own Drive and the temporary Colab session; the models run on the Colab machine.

## Repository layout

```
notebooks/    ratear-v7-large.ipynb · ratear-v7-normal.ipynb · ratear-v7-turbo.ipynb
              ratear-v6.ipynb (single-pass champion)
docs/         DESIGN.md — the two-pass + literacy-judge design document
assets/       project icon and images
CHANGELOG.md  release history
```

## Roadmap

- **Judge exam sets** — the gate ships in the v7 notebooks; the author's exam set stays private (private graded clips). Build your own from disagreements you have graded — Step 9 documents the format.
- **Speaker-splitter comparison** — a commercial diarization tier tested against pyannote community-1 on the overlap gold set.
- **Local GPU support** — the same notebooks, run off Colab.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Nathan Beitelman**
