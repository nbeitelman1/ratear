"""No real waits, network, tokens or model downloads."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from hub_load import Cooldown, Throttled, server_delay


class Policy(unittest.TestCase):
    def setUp(self):
        self.t = 0
        self.delays = []
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))
        self.policy = Cooldown('champion', lambda: self.t, self.sleep, lambda: 0)
        self.req = SimpleNamespace(method='GET', url='not-for-logs')

    def sleep(self, n):
        self.delays.append(n)
        self.t += n

    def response(self, code=429, **headers):
        return SimpleNamespace(status_code=code, headers=headers, close=Mock())

    def test_field_waits_and_success(self):
        for seconds in (28, 21):
            limited = self.response(**{'Retry-After': str(seconds)})
            ok = self.response(200)
            send = Mock(side_effect=[limited, ok])
            self.assertIs(self.policy(send, self.req), ok)
            limited.close.assert_called_once()
            ok.close.assert_not_called()
            self.assertEqual(send.call_count, 2)
        self.assertEqual(self.delays, [29, 22])
        text = self.output.getvalue()
        self.assertIn('attempt 2/8 in 29.00s', text)
        self.assertNotIn(self.req.url, text)

    def test_date_buckets_and_bad_headers(self):
        self.assertEqual(server_delay({'retry-after': 'Thu, 01 Jan 1970 00:01:00 GMT'}, 20.25), 40)
        self.assertEqual(server_delay({'Retry-After': '12', 'RateLimit': '"api";r=0;t=28'}, 0), 28)
        self.assertEqual(server_delay({'Retry-After': '12', 'RateLimit': '"api";r=9;t=50'}, 0), 12)
        self.assertEqual(server_delay({'retry-after': 'oops'}, 0), 0)
        self.assertEqual(server_delay({'retry-after': '6.1'}, 0), 7)

    def test_exhaustion_does_not_trigger_notebook_fallback(self):
        r = self.response()
        send = Mock(return_value=r)
        with self.assertRaisesRegex(Throttled, 'HTTP 429 after 8 attempts; waits_s='):
            try:
                self.policy(send, self.req)
            except Exception:
                self.fail('ordinary loader exception can trigger a fallback')
        self.assertEqual(self.delays, [5, 10, 20, 40, 80, 120, 120])
        self.assertEqual(r.close.call_count, 8)
        self.assertIn('[FAIL] load/champion', self.output.getvalue())
        with self.assertRaises(Throttled):
            self.policy(send, self.req)
        self.assertEqual(send.call_count, 8)

    def test_never_retry_early(self):
        send = Mock(return_value=self.response(**{'Retry-After':'600'}))
        with self.assertRaisesRegex(Throttled, 'exceeds retry budget'):
            self.policy(send, self.req)
        send.assert_called_once()
        self.assertFalse(self.delays)

    def test_shared_pause_and_extension(self):
        self.policy.until = 8
        def extend(n):
            self.sleep(n)
            if self.t == 8:
                self.policy.until = 25
        self.policy.sleep = extend
        self.policy(lambda req: self.response(200), self.req)
        self.assertEqual(self.delays, [8, 17])

    def test_no_replay_for_writes_or_other_errors(self):
        for method, status in [('POST',429),('PUT',429),('GET',403),('HEAD',401),('GET',404),('GET',500)]:
            self.req.method = method
            send = Mock(return_value=self.response(status))
            self.assertEqual(self.policy(send,self.req).status_code,status)
            send.assert_called_once()
        with self.assertRaises(KeyboardInterrupt):
            self.policy(Mock(side_effect=KeyboardInterrupt), self.req)
        self.assertFalse(self.delays)

    def test_transport_when_hub_present(self):
        from importlib.util import find_spec
        if not find_spec('huggingface_hub'):
            self.skipTest('Run hub_smoke.py with each pinned interpreter')
        subprocess.run([sys.executable, '-I', '-B', Path(__file__).with_name('hub_smoke.py')], check=True)


if __name__ == '__main__':
    unittest.main()
