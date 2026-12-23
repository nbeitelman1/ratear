"""Installer contracts. No packages downloaded, GPU or operator inputs required."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import colab_install as setup


class Installer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_nonzero_child_in_kernel_stream(self):
        # redirect_stdout captures Python writes, NOT an inherited child fd.
        output = io.StringIO()
        script = ('import sys;print("sync stdout");'
                  'print("native load error", file=sys.stderr);sys.exit(17)')
        with contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, r'\[FAIL\] champion/sync: exit 17'):
                setup.step('champion/sync', [sys.executable, '-u', '-c', script], setup.clean_env())
        lines = output.getvalue()
        self.assertIn('[START] champion/sync', lines)
        self.assertIn('sync stdout', lines)
        self.assertIn('native load error', lines)
        self.assertNotIn('[OK]', lines)

    def test_signal_and_missing_executable(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'probe: signal 15'):
                setup.step('probe', [sys.executable, '-c', 'import os;os.kill(os.getpid(),15)'], {})
            with self.assertRaisesRegex(RuntimeError, 'probe:'):
                setup.step('probe', [self.work / 'missing'], {})

    def test_environment(self):
        with patch.dict(os.environ, HF_TOKEN='fixture', PYTHONPATH='/fixture', UV_SYSTEM_PYTHON='1',
                        VIRTUAL_ENV='host', PIP_INDEX_URL='invalid', CUDA_VISIBLE_DEVICES='0'):
            for env in [setup.clean_env(),setup.runtime_env(self.work / 'bin/python')]:
                self.assertFalse({'HF_TOKEN','PYTHONPATH','UV_SYSTEM_PYTHON','VIRTUAL_ENV','PIP_INDEX_URL'} & env.keys())
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        for msg in ('authorization: Bearer fixture', 'hf_fixture', 'API_KEY=fixture', 'https://example.org/?k=fixture'):
            self.assertNotIn('fixture', setup.redact(msg))

    def test_no_reusing_partial_work(self):
        (self.work / 'challenger').mkdir()
        with patch.object(setup, 'step') as run:
            with self.assertRaisesRegex(RuntimeError, 'fresh work'):
                setup.install(self.work)
            run.assert_not_called()

    def test_order_and_version(self):
        with patch.object(setup,'step') as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.install(self.work), self.work / 'champion/bin/python')
        calls = {item.args[0]:item.args[1] for item in run.call_args_list}
        self.assertEqual(list(calls), ['host/ffmpeg', 'host/ffprobe', 'bootstrap/uv', 'bootstrap/uv-version',
            'bootstrap/managed-python', 'champion/venv', 'champion/interpreter', 'champion/sync', 'champion/check',
            'challenger/venv', 'challenger/interpreter', 'challenger/sync', 'challenger/check',
            'champion/libraries', 'challenger/libraries', 'contracts/offline', 'champion/cuda', 'challenger/cuda'])
        for role in setup.ROLES:
            self.assertIn('--managed-python', calls[role+'/venv'])
            self.assertIn('3.12.13', calls[role+'/venv'])
            self.assertEqual(calls[role+'/sync'][-1],setup.ROOT / (role+'.lock'))
            self.assertEqual(calls[role+'/cuda'][0], self.work / role / 'bin/python')

    def test_no_false_success(self):
        for boundary in ('bootstrap/managed-python', 'champion/sync', 'challenger/check',
                         'champion/libraries', 'contracts/offline', 'champion/cuda', 'challenger/cuda'):
            with self.subTest(boundary=boundary):
                seen = []
                def stop(label, *args, **kwargs):
                    seen.append(label)
                    if label == boundary:
                        raise RuntimeError(boundary)
                cap = io.StringIO()
                with patch.object(setup, 'step', stop), contextlib.redirect_stdout(cap):
                    with self.assertRaisesRegex(RuntimeError, boundary):
                        setup.install(self.work)
                self.assertEqual(seen[-1], boundary)
                self.assertNotIn('SETUP PASSED', cap.getvalue())

    def test_non_gpu_is_not_a_pass(self):
        from types import SimpleNamespace
        fake = SimpleNamespace(__version__='fixture', version=SimpleNamespace(cuda=None),
                               cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, torch=fake), contextlib.redirect_stdout(io.StringIO()):
            for role in setup.ROLES:
                with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
                    setup.probe(role, 'cuda')


if __name__ == '__main__':
    unittest.main()
