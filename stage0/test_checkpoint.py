"""Offline contracts for checkpoint.py: fingerprinting + crash resume.

No GPU, models, network or credentials — the pipeline under test is fake;
only the CheckpointStore bookkeeping is real.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint import CheckpointStore, input_fingerprint, _demo_pipeline


class Fingerprint(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / 'in'
        self.src.mkdir()
        (self.src / 'a.wav').write_bytes(b'first tape audio bytes')
        (self.src / 'b.mp3').write_bytes(b'second tape audio bytes')
        (self.src / 'notes.txt').write_text('not audio — must be ignored')

    def test_stable_across_calls(self):
        one = input_fingerprint(self.src, 'large')
        two = input_fingerprint(self.src, 'large')
        self.assertEqual(one, two)
        self.assertEqual(len(one), 64)
        int(one, 16)  # hex digest

    def test_ignores_non_audio_and_order(self):
        base = input_fingerprint(self.src, 'large')
        (self.src / 'notes.txt').write_text('changed, still not audio')
        self.assertEqual(input_fingerprint(self.src, 'large'), base)
        (self.src / 'c.flac').write_bytes(b'third tape')
        self.assertNotEqual(input_fingerprint(self.src, 'large'), base)

    def test_changes_with_contents(self):
        base = input_fingerprint(self.src, 'large')
        data = bytearray((self.src / 'a.wav').read_bytes())
        data[0] ^= 0xFF  # same size, different bytes
        (self.src / 'a.wav').write_bytes(bytes(data))
        self.assertNotEqual(input_fingerprint(self.src, 'large'), base)

    def test_changes_with_size(self):
        base = input_fingerprint(self.src, 'large')
        with open(self.src / 'b.mp3', 'ab') as handle:
            handle.write(b'x')
        self.assertNotEqual(input_fingerprint(self.src, 'large'), base)

    def test_changes_with_tier_and_extra(self):
        base = input_fingerprint(self.src, 'large')
        self.assertNotEqual(input_fingerprint(self.src, 'normal'), base)
        self.assertNotEqual(
            input_fingerprint(self.src, 'large', {'exam': '/tmp/exam.json'}),
            base)
        self.assertEqual(
            input_fingerprint(self.src, 'large', {'refs': None, 'exam': None}),
            input_fingerprint(self.src, 'large', {'exam': None, 'refs': None}))


class Store(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / 'out'

    def test_fresh_then_resume(self):
        store = CheckpointStore(self.out)
        self.assertEqual(store.begin('fp-1', tier='large'), 'fresh')
        self.assertTrue((self.out / '_stage0_checkpoint.json').is_file())
        self.assertFalse(store.is_complete())
        store.mark_stage('setup', {'cells': [14, 16]})
        store.mark_stage('champion')
        self.assertTrue(store.completed('setup'))
        self.assertTrue(store.completed('champion'))
        self.assertFalse(store.completed('pass2'))
        self.assertEqual(store.stages(), ['setup', 'champion'])

        # A new store instance (a new process) rejoins the same run.
        again = CheckpointStore(self.out)
        self.assertEqual(again.begin('fp-1', tier='large'), 'resume')
        self.assertTrue(again.completed('setup'))
        self.assertEqual(again.stages(), ['setup', 'champion'])
        again.mark_stage('pass2')
        again.finish()
        self.assertTrue(again.is_complete())
        third = CheckpointStore(self.out)
        self.assertEqual(third.begin('fp-1', tier='large'), 'resume')
        self.assertTrue(third.is_complete())

    def test_manifest_shape(self):
        store = CheckpointStore(self.out)
        store.begin('fp-1', tier='normal')
        store.mark_stage('setup', {'cells': [14, 16]})
        manifest = json.loads((self.out / '_stage0_checkpoint.json').read_text())
        self.assertEqual(manifest['version'], 1)
        self.assertEqual(manifest['fingerprint'], 'fp-1')
        self.assertEqual(manifest['tier'], 'normal')
        self.assertIn('created', manifest)
        self.assertIn('updated', manifest)
        self.assertFalse(manifest['complete'])
        self.assertEqual(manifest['stages']['setup']['detail'],
                         {'cells': [14, 16]})
        self.assertIn('at', manifest['stages']['setup'])

    def test_mismatched_fingerprint(self):
        store = CheckpointStore(self.out)
        self.assertEqual(store.begin('fp-1'), 'fresh')
        store.mark_stage('setup')
        other = CheckpointStore(self.out)
        self.assertEqual(other.begin('fp-2'), 'mismatch')
        # The foreign manifest is left exactly as found.
        manifest = json.loads((self.out / '_stage0_checkpoint.json').read_text())
        self.assertEqual(manifest['fingerprint'], 'fp-1')
        self.assertIn('setup', manifest['stages'])

    def test_tier_mismatch(self):
        store = CheckpointStore(self.out)
        self.assertEqual(store.begin('fp-1', tier='large'), 'fresh')
        other = CheckpointStore(self.out)
        self.assertEqual(other.begin('fp-1', tier='normal'), 'mismatch')

    def test_corrupt_manifest_is_mismatch(self):
        self.out.mkdir(parents=True)
        manifest = self.out / '_stage0_checkpoint.json'
        for junk in (b'not json at all', b'{"version": 99}', b'[1, 2, 3]',
                     b'{"version": 1, "stages": {}}'):
            manifest.write_bytes(junk)
            store = CheckpointStore(self.out)
            self.assertEqual(store.begin('fp-1'), 'mismatch', junk)
            self.assertFalse(store.completed('setup'))
            self.assertFalse(store.is_complete())
            # Never silently overwritten.
            self.assertEqual(manifest.read_bytes(), junk)


class ResumeDemonstration(unittest.TestCase):
    """Acceptance test: kill between stages, resume, byte-equal output."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / 'in'
        self.src.mkdir()
        (self.src / 'tape.wav').write_bytes(b'fake audio bytes')
        self.fingerprint = input_fingerprint(self.src, 'demo')

    def test_resume_skips_completed_stage(self):
        # Control: uninterrupted run.
        control_dir = self.root / 'control'
        control_log = []
        control = _demo_pipeline(CheckpointStore(control_dir), control_dir,
                                 control_log, self.fingerprint)
        self.assertEqual(control_log, ['A', 'B', 'C'])

        # Run 1: killed after stage A.
        crash_dir = self.root / 'crashed'
        work_log = []
        with self.assertRaises(RuntimeError):
            _demo_pipeline(CheckpointStore(crash_dir), crash_dir, work_log,
                           self.fingerprint, fail_after='A')
        self.assertEqual(work_log, ['A'])

        # Run 2: a brand-new store, like a brand-new process.
        store = CheckpointStore(crash_dir)
        self.assertEqual(store.begin(self.fingerprint, tier='demo'), 'resume')
        self.assertTrue(store.completed('A'))
        self.assertFalse(store.completed('B'))
        combined = _demo_pipeline(store, crash_dir, work_log,
                                  self.fingerprint)

        # Stage A executed exactly once across both runs; B and C ran in run 2.
        self.assertEqual(work_log, ['A', 'B', 'C'])
        self.assertEqual(work_log.count('A'), 1)
        # Final output is byte-equal to the uninterrupted control run.
        self.assertEqual(combined, control)
        self.assertEqual((crash_dir / 'combined.txt').read_bytes(),
                         (control_dir / 'combined.txt').read_bytes())
        self.assertTrue(store.is_complete())
        self.assertEqual(store.stages(), ['A', 'B', 'C'])

    def test_resume_refuses_changed_inputs(self):
        out = self.root / 'out'
        log = []
        with self.assertRaises(RuntimeError):
            _demo_pipeline(CheckpointStore(out), out, log,
                           self.fingerprint, fail_after='A')
        (self.src / 'tape.wav').write_bytes(b'different audio entirely')
        changed = input_fingerprint(self.src, 'demo')
        self.assertNotEqual(changed, self.fingerprint)
        with self.assertRaises(ValueError):
            _demo_pipeline(CheckpointStore(out), out, log, changed)
        self.assertEqual(log, ['A'])  # nothing further ran


if __name__ == '__main__':
    unittest.main()
