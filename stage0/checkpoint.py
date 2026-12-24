"""Crash-recovery checkpoints for stage0 runs (Workstream B, RatEar v8 7.4).

Pure Python standard library only. This module does not run any pipeline
stage itself; it records *which* stages of ``run.transcribe()`` have
finished, keyed to a fingerprint of the exact inputs, so a run killed
mid-way (Colab disconnect, OOM, HuggingFace 429 wait abandoned, ...) can
be restarted against the same output directory instead of starting over.

Design contract — how ``run.py`` will wire this in (coordinator's step):

(a) Before creating the output directory, ``transcribe()`` computes
    ``fp = input_fingerprint(source, tier, extra={'refs': refs, 'exam': exam})``
    and constructs ``store = CheckpointStore(output)``.
(b) ``store.begin(fp, tier=tier)`` decides:
      - ``'fresh'``    — no manifest (or no output dir yet): proceed exactly
                         as today; ``begin`` has created the output dir and
                         an empty manifest.
      - ``'resume'``   — a manifest exists and its fingerprint matches:
                         KEEP the existing output directory (do *not* call
                         ``output.mkdir(..., exist_ok=False)`` — that is
                         what makes every restart fail today). Re-run the
                         stage sequence as usual and rely on the notebook
                         cells' own caching (cell 24 caches champion
                         results) plus the final ``validate()`` to only
                         redo what is actually missing. ``store.completed``
                         may be consulted for logging/skipping bookkeeping,
                         but the cells + ``validate()`` are the authority
                         on what output exists.
      - ``'mismatch'`` — a manifest exists but its fingerprint differs, or
                         the manifest is corrupt/unparseable: ABORT with a
                         clear error. Never trust, never silently delete,
                         never overwrite the foreign manifest.
(c) After each ``execute()`` stage in ``transcribe()`` (namespace/setup
    cells 14+16, champion pass cell 24, judge exam cell 22, pass-2 +
    judge + write cell 25), call ``store.mark_stage(name)``.
(d) After ``validate()`` passes, call ``store.finish()``.

On a resume where ``store.is_complete()`` is true and the final outputs
validate, there is nothing to do: the run already finished.

What this deliberately does NOT do:

- It does not checkpoint inside a stage. Granularity is one mark per
  ``execute()`` stage, matching the stage boundaries ``transcribe()``
  already has.
- It does not touch the ``Engines`` worker-respawn design. The worker
  subprocess is still respawned whenever the called method changes (one
  challenger family in memory at a time — GPU memory is the constraint,
  sub-20GB cards exist). Recovery here is at the run/stage level only.
- A corrupt manifest is a ``'mismatch'``, never a silent ``'fresh'``:
  starting over on top of unknown output is how bad transcripts ship.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

MANIFEST_NAME = '_stage0_checkpoint.json'
MANIFEST_VERSION = 1
AUDIO_EXTENSIONS = {'.mp3', '.m4a', '.wav', '.mp4', '.aac', '.ogg',
                    '.flac', '.wma', '.mov'}
_CHUNK = 1024 * 1024
_CORRUPT = object()  # sentinel: manifest exists but cannot be trusted


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _extra_json(extra):
    """Deterministic JSON for the ``extra`` mapping (paths become strings)."""
    def normalize(value):
        if isinstance(value, dict):
            return {str(key): normalize(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)  # Path and friends
    return json.dumps(normalize(extra or {}), sort_keys=True,
                      separators=(',', ':'))


def input_fingerprint(source_dir, tier, extra=None):
    """Hex sha256 fingerprint of everything that determines a run's output.

    Covers, in sorted relative-name order, every audio file in
    ``source_dir`` (by relative name, byte size, and a streamed sha256 of
    its contents), plus ``tier`` and the JSON of ``extra`` (intended for
    the refs/exam paths selected for the run). Same inputs -> same digest,
    on any machine, in any call order. Non-audio files are ignored,
    matching the file selection ``run.transcribe()`` itself performs.
    """
    source = Path(source_dir)
    entries = []
    for path in source.iterdir():
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            entries.append((path.relative_to(source).as_posix(),
                            path.stat().st_size, _file_sha256(path)))
    entries.sort()
    digest = hashlib.sha256()
    digest.update(b'ratear-stage0-fingerprint-v1\0')
    digest.update(str(tier).encode('utf-8'))
    digest.update(b'\0')
    digest.update(_extra_json(extra).encode('utf-8'))
    digest.update(b'\0')
    for name, size, file_hash in entries:
        digest.update(name.encode('utf-8'))
        digest.update(b'\0')
        digest.update(str(size).encode('ascii'))
        digest.update(b'\0')
        digest.update(file_hash.encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


class CheckpointStore:
    """Stage-completion manifest living inside the run's output directory."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.manifest_path = self.output_dir / MANIFEST_NAME
        self._fingerprint = None
        self._tier = None
        self._manifest = None

    # -- disk helpers -----------------------------------------------------

    def _load(self):
        """Manifest dict, None if absent, _CORRUPT if present but untrusted."""
        try:
            raw = self.manifest_path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            return _CORRUPT
        try:
            data = json.loads(raw)
        except ValueError:
            return _CORRUPT
        if not isinstance(data, dict):
            return _CORRUPT
        if data.get('version') != MANIFEST_VERSION:
            return _CORRUPT
        if not isinstance(data.get('fingerprint'), str):
            return _CORRUPT
        if not isinstance(data.get('stages'), dict):
            return _CORRUPT
        return data

    def _current(self):
        """Best readable manifest: fresh from disk, else the in-memory copy."""
        loaded = self._load()
        if isinstance(loaded, dict):
            self._manifest = loaded
            return loaded
        return self._manifest

    def _save(self, manifest):
        """Atomic manifest write: temp file in the same dir + os.replace."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest['updated'] = _utc_now()
        fd, tmp_name = tempfile.mkstemp(dir=str(self.output_dir),
                                        prefix=MANIFEST_NAME + '.',
                                        suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                # No sort_keys: the stages dict must keep mark order.
                json.dump(manifest, handle, indent=2)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.manifest_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._manifest = manifest

    def _ensure(self):
        manifest = self._current()
        if manifest is not None:
            return manifest
        if self._load() is _CORRUPT:
            raise ValueError('Checkpoint manifest is corrupt or from an '
                             'incompatible version; refusing to trust it: '
                             + str(self.manifest_path))
        now = _utc_now()
        manifest = {'version': MANIFEST_VERSION,
                    'fingerprint': self._fingerprint,
                    'tier': self._tier,
                    'created': now,
                    'updated': now,
                    'complete': False,
                    'stages': {}}
        self._save(manifest)
        return manifest

    # -- public API ---------------------------------------------------------

    def begin(self, fingerprint, tier=None):
        """Start or rejoin a run. Returns 'fresh' | 'resume' | 'mismatch'.

        'fresh': no manifest existed; a new one has been written (the
        output directory is created if needed). 'resume': a manifest with
        the same fingerprint exists; its recorded stages stand. 'mismatch':
        an existing manifest names a different fingerprint (or is corrupt)
        — the caller must refuse to run; the foreign manifest is left
        exactly as found.
        """
        self._fingerprint = fingerprint
        if tier is not None:
            self._tier = tier
        loaded = self._load()
        if loaded is None:
            now = _utc_now()
            self._save({'version': MANIFEST_VERSION,
                        'fingerprint': fingerprint,
                        'tier': tier,
                        'created': now,
                        'updated': now,
                        'complete': False,
                        'stages': {}})
            return 'fresh'
        if loaded is _CORRUPT:
            return 'mismatch'
        if loaded['fingerprint'] != fingerprint:
            return 'mismatch'
        if tier is not None and loaded.get('tier') not in (None, tier):
            return 'mismatch'
        self._manifest = loaded
        return 'resume'

    def mark_stage(self, stage, detail=None):
        """Record one finished stage (atomic manifest rewrite)."""
        manifest = self._ensure()
        manifest['stages'][stage] = {'at': _utc_now(), 'detail': detail}
        self._save(manifest)

    def completed(self, stage):
        """True if ``stage`` was marked by this or a previous process."""
        manifest = self._current()
        return bool(manifest) and stage in manifest.get('stages', {})

    def stages(self):
        """Stage names marked so far, in the order they were marked."""
        manifest = self._current()
        if not manifest:
            return []
        return list(manifest.get('stages', {}))

    def finish(self):
        """Mark the whole run complete (call only after validate() passes)."""
        manifest = self._ensure()
        manifest['complete'] = True
        manifest['completed_at'] = _utc_now()
        self._save(manifest)

    def is_complete(self):
        """True if a previous (or this) process called finish()."""
        manifest = self._current()
        return bool(manifest) and bool(manifest.get('complete'))


# -- Runnable resume demonstration -------------------------------------------
# The same fake pipeline the acceptance test in test_checkpoint.py drives:
# three stages, each appending its name to a shared work log and writing a
# stage output file. Stage outputs combine deterministically.

_DEMO_STAGES = ('A', 'B', 'C')


def _demo_pipeline(store, output_dir, work_log, fingerprint, fail_after=None):
    """Run the fake 3-stage pipeline, skipping stages already checkpointed.

    Raises RuntimeError right after marking ``fail_after`` (simulated kill:
    the process dies between stages, the manifest and stage files remain).
    Returns the combined output bytes.
    """
    verdict = store.begin(fingerprint, tier='demo')
    if verdict == 'mismatch':
        raise ValueError('Checkpoint fingerprint mismatch; refusing to run')
    for stage in _DEMO_STAGES:
        if store.completed(stage):
            continue
        work_log.append(stage)
        (output_dir / f'stage_{stage}.txt').write_text(f'stage {stage}\n')
        store.mark_stage(stage, {'stage': stage})
        if stage == fail_after:
            raise RuntimeError('simulated kill after stage ' + stage)
    combined = b''.join((output_dir / f'stage_{stage}.txt').read_bytes()
                        for stage in _DEMO_STAGES)
    (output_dir / 'combined.txt').write_bytes(combined)
    store.finish()
    return combined


def _run_demo():
    import tempfile as _tempfile
    with _tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'in'
        source.mkdir()
        (source / 'tape.wav').write_bytes(b'fake audio bytes for the demo')
        fingerprint = input_fingerprint(source, 'demo')

        # Control: one uninterrupted run.
        control_dir = root / 'control'
        control_log = []
        control = _demo_pipeline(CheckpointStore(control_dir), control_dir,
                                 control_log, fingerprint)
        assert control_log == list(_DEMO_STAGES), control_log

        # Crashed run: killed after stage A, then restarted from scratch
        # (a brand-new CheckpointStore, like a brand-new process).
        crash_dir = root / 'crashed'
        work_log = []
        try:
            _demo_pipeline(CheckpointStore(crash_dir), crash_dir, work_log,
                           fingerprint, fail_after='A')
            print('FAIL: simulated kill did not raise')
            return 1
        except RuntimeError:
            pass
        store = CheckpointStore(crash_dir)
        assert store.begin(fingerprint, tier='demo') == 'resume'
        assert store.completed('A') and not store.completed('B')
        combined = _demo_pipeline(store, crash_dir, work_log, fingerprint)

        ok = (work_log == list(_DEMO_STAGES)          # A ran exactly once
              and combined == control                  # byte-equal output
              and store.is_complete())
        print('work log across both runs:', work_log)
        print('combined output byte-equal to uninterrupted run:', combined == control)
        print('PASS' if ok else 'FAIL')
        return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(_run_demo())
