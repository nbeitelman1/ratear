# Stage 0 | RatEar v7.2 on a fresh Colab GPU

Open `notebooks/ratear-stage0.ipynb` in Google Colab. Run the cells in order in a **new** GPU session. Start with generated speech on Large, not a personal recording. This is a compatibility candidate, not a new transcription engine or an accuracy release. It does not update the four existing notebooks. For rollback reopen the previous notebook and its original output location.

## Before starting

- Linux x86-64 with a CUDA 12.8-compatible driver, FFmpeg and ffprobe. Check available compute quota, disk and model licenses before running. Large downloads can exceed tens of GB; quantizing at load time does not make the download small. Do not buy compute for this check. A100 40 GB is the primary target. On a T4 or other GPU under 20 GiB the harness requests batch 4 and the 14B judge rather than 32B; pre-Ampere uses FP16 instead of BF16. Neither GPU fit nor model quality is inferred from dependency resolution.
- Accept access conditions for [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) and any other gated checkpoints. Use Colab Secrets `HF_TOKEN` (read). Never put secrets in code or command arguments. The notebook uses network for public code, packages, model assets and NLTK data. Model weights and upstream data are not vendored or revision-locked. Use trusted sources only: pyannote 4.0.7 itself loads checkpoint metadata with `weights_only=False`; there is no global torch override. No external transcription or Shazam request. Existing songs-only and optional upload workflows remain in the untouched originals; do not run those notebooks for this check.
- Default synthetic mode needs no Drive. The FFmpeg flite source or an espeak-ng fallback generates a short English passage. Private field checks are separate. If using Drive, grant access only in an approved environment; select a dedicated folder with distinct filename stems. Inputs, outputs, notebook logs, vocabulary, references and assessments stay private. Do not save executed cells to Git. Read only existing human-confirmed references with REFS; no enrollment. A reference match is not a naming accuracy result.

## Build contract

The launcher fetches the exact runner revision printed in its first cell. The public build path is `run.py:program`, not a private generator or a Drive shim. It verifies the three source blob IDs from `66397d99a7b5ae0c3583b62d74686a128020d85d`, then compiles the selected original cells in memory with explicit adaptations. No modified 190 KB notebook copies. For a future runner change, repin the launcher in a following commit. If the pin cannot be fetched, stop rather than selecting a moving branch.

- `uv` 0.11.33 creates isolated CPython 3.12 environments, using managed Python if necessary. The lock files are exact version sets, not wheel hashes. Champion: WhisperX 3.8.6, Transformers 4 and Hub 0.36.2; challenger: Transformers 5.27.1 and Hub 2.8.0. Torch and torchaudio are 2.8.0 in both (Cohere needs forced_align and merge_tokens); torchvision 0.23.0 and torchcodec 0.7.0 in the champion. Setup checks package consistency and actual imports before use. Failures stop the run; start a fresh session to reset.
- `community.json` reconstructs the pyannote 4.0.7 SpeakerDiarization defaults using explicit segmentation, embedding and PLDA subfolders and VBx clustering. This is a public reconstruction, not a claim of identity to any unpublished config. It is read anew on every launch. The harness uses `token=`, the SpeechBrain classifier module and the original run options. Voice references are read in place. Optional exam files are explicitly selected, not discovered across Drive. There is no prior transcript in a new output directory, so the optional exam is context-free.
- The champion process runs the original Whisper large-v3, alignment, diarization, voice matching, comparison logic and writers. It runs 10a before the exam to release models before loading the judge. Turbo retains the speaker pipeline. Challenger calls use a local inherited socket pair, no server or tunnel, one family at a time. The child uses equivalent 16 kHz mono FFmpeg decoding, a private temporary WAV and the processor's special-token-free decoding for alignment. A failed fallback window or partial third-engine invocation count is a failed smoke check, not an accepted partial result. A fresh output directory prevents stale TXT or cache reuse. Partial files from a failed run are not accepted; interrupted resume is not a Stage 0 claim.

## Reproduce the offline contracts

From the repository root with Python 3.12 and FFmpeg, install NumPy and SoundFile in a scratch environment. Run:

```bash
python -B -m unittest discover -s stage0 -v
for role in champion challenger; do
  uv --no-config pip compile --only-binary :all: --python-version 3.12 --python-platform x86_64-manylinux_2_35 --no-annotate --no-header stage0/$role.lock -o /tmp/$role.resolved --quiet
  diff -u stage0/$role.lock /tmp/$role.resolved || exit 1
done
```

These tests exercise the actual orchestration, FFmpeg, a child process and fixtures for the model and writer boundaries. They cannot prove model loading, speaker quality or live Colab behavior.

## Field acceptance — still required

1. New Colab GPU runtime, no preinstalled shims or manual fixes. Check exact runner SHA, GPU, both isolated installs, probes and offline tests. If using a T4, record it separately.
2. Run synthetic Large end-to-end. Confirm the champion aligns words, diarization executes, Cohere returns timed speech, and the overlap engine runs. Record the actual judge and third-engine invocation status; agreement can leave an optional engine unexercised. If necessary use an approved test with disagreements. Repeat Normal and Turbo for their respective paths. Confirm TXT, JSON, nonempty SRT, matching stats, and both judge logs where applicable. Manually inspect actual timings and playback. Recycle the runtime, repeat from the repo and verify no lost configuration. Only a real clean run closes the fresh-runtime gate.
3. All artifacts remain provisional. v7.2's score, blind labels, third-word admission, escalation and timing limitations remain for the separate integrity PR. An optional or missing exam can still be described as passed by legacy output. Do not use this to qualify any judge, promote the candidate or replace the incumbent. Test private references and other field gates privately. Return only a sanitized delta if blocked: package versions, failing component, expected behavior. No logs, recordings, personal names, paths or token values.
