"""Rate limits for synchronous model reads in isolated Stage 0 processes only."""
import math
import os
from email.utils import parsedate_to_datetime
from pathlib import Path
import re
import threading
import time


class Throttled(SystemExit):
    # The notebook catches Exception for optional engines and judge fallbacks.
    # A spent throttle budget must terminate this CLI worker, not select a model.
    pass


def server_delay(headers, now):
    """Minimum delay: Retry-After seconds / HTTP date, or Hub exhausted bucket."""
    values = {k.lower(): v.strip() for k, v in headers.items()}
    raw = values.get('retry-after', '')
    delay = 0
    if re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', raw):
        delay = float(raw)
    elif raw:
        try:
            date = parsedate_to_datetime(raw)
            if date.tzinfo is not None:
                delay = max(0, date.timestamp() - now)
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    for rule in values.get('ratelimit', '').split(','):
        if re.search(r';\s*r\s*=\s*0\s*(?:;|$)', rule):
            match = re.search(r';\s*t\s*=\s*([0-9]+)\s*(?:;|$)', rule)
            if match:
                delay = max(delay, float(match[1]))
    return math.ceil(delay) if math.isfinite(delay) else math.inf


class Cooldown:
    """Share a not-before instant between concurrent shard requests in one process."""
    attempts = 8
    seconds = 480

    def __init__(self, role, clock=time.monotonic, sleep=time.sleep, wall=time.time):
        self.label = 'load/' + role
        self.clock, self.sleep, self.wall = clock, sleep, wall
        self.lock = threading.Lock()
        self.until = 0.0
        self.stopped = None

    def stop(self, index, history, why):
        # Called with lock held. Do not print URLs, request objects or headers.
        self.stopped = (f'[FAIL] {self.label} HTTP 429 after {index} attempts; '
                        f'waits_s={history}; {why}')
        print(self.stopped, flush=True)
        raise Throttled(self.stopped)

    def __call__(self, send, request):
        if request.method not in ('GET', 'HEAD'):
            return send(request)
        history = []
        deadline = None
        for index in range(1, self.attempts + 1):
            while True:
                with self.lock:
                    if self.stopped:
                        raise Throttled(self.stopped)
                    now = self.clock()
                    wait = self.until - now
                    if deadline is None and wait > 0:
                        deadline = now + self.seconds
                    if deadline is not None and (now >= deadline or self.until >= deadline):
                        self.stop(index - 1, history, 'cooldown exceeds retry budget')
                    if wait <= 0:
                        break
                    history.append(round(wait, 3))
                    print(f'[WAIT] {self.label} HTTP 429; attempt {index}/{self.attempts} '
                          f'in {wait:.2f}s', flush=True)
                self.sleep(wait)
            response = send(request)
            if response.status_code != 429:
                if history:
                    print(f'[RESUMED] {self.label} attempt {index}/{self.attempts}; '
                          f'HTTP {response.status_code}', flush=True)
                return response
            try:
                floor = server_delay(response.headers, self.wall())
            finally:
                response.close()
            with self.lock:
                now = self.clock()
                if deadline is None:
                    deadline = now + self.seconds
                if index == self.attempts:
                    self.stop(index, history, 'attempt limit')
                # Leave one second for clock granularity. Never truncate a long
                # server delay to a shorter sleep; fail instead if out of budget.
                delay = max(floor + 1, min(120, 5 * 2**(index - 1)))
                self.until = max(self.until, now + delay)
                if self.until >= deadline:
                    self.stop(index, history, f'required delay {delay}s exceeds retry budget')


def install(role, policy=None):
    # Both venvs and child workers share the runtime's native Hub blob cache.
    # Do not force a download or put weights, tokens or signed URLs in Drive.
    home = Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface'))
    os.environ.setdefault('HF_HUB_CACHE', str(home / 'hub'))
    import huggingface_hub as hub
    from huggingface_hub.utils import _http
    if hub.__version__ == '0.36.2':
        register, default = hub.configure_http_backend, _http._default_backend_factory
    elif hub.__version__ == '2.8.0':
        register, default = hub.set_client_factory, _http.default_client_factory
    else:
        raise RuntimeError('Unexpected Hub version; check Stage 0 locks')
    retry = policy if policy is not None else Cooldown(role)

    def wrap(target):
        original = target.send

        def send(request, *args, **kwargs):
            def once(req):
                return original(req, *args, **kwargs)
            return retry(once, request)

        target.send = send

    def factory():
        client = default()
        if hub.__version__ == '0.36.2':
            # requests.Session.send is recursive on redirects. Wrap the
            # adapters instead. Retain Hub offline, trace and timeout hooks.
            for adapter in set(client.adapters.values()):
                wrap(adapter)
        else:
            wrap(client)
        return client

    register(factory)
    print(f'[READY] load/{role} Hub {hub.__version__}: shared cache, 429 backoff', flush=True)
    return lambda: register(default)
