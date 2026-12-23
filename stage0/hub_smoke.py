"""Run in a disposable child: use a real pinned client with synthetic wire data."""
import contextlib
import io
import os
from pathlib import Path
import runpy
import socket
import tempfile
import time
from unittest.mock import Mock


def check(root):
    os.environ.clear()
    os.environ.update(HOME=str(root), HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
    socket.socket.connect = socket.getaddrinfo = time.sleep = Mock(side_effect=AssertionError('network or real sleep'))
    mod = runpy.run_path(str(Path(__file__).with_name('hub_load.py')))
    import huggingface_hub as hub
    from huggingface_hub.utils import _http
    old = hub.__version__ == '0.36.2'
    base = 'https://test.invalid'
    commit = 'a' * 40
    cache = root/'.cache/huggingface/hub'
    codes, log = [], []
    now = [0.0]
    def wait(delay):
        now[0] += delay

    def answer(req):
        assert req.headers['X-Amzn-Trace-Id'] and 'authorization' not in req.headers
        log.append((req.method, req.headers.get('Range')))
        code = codes.pop(0)
        data = b'{"branches":[],"converts":[],"tags":[]}'
        if '/resolve/' in str(req.url):
            data = b'bc' if code == 206 else b'abc'
        headers = {'X-Repo-Commit':commit, 'ETag':'"etag"', 'Content-Length':str(len(data))}
        if code == 429:
            headers['Retry-After'] = '21'
        if code == 206:
            headers['Content-Range'] = 'bytes 1-2/3'
        return code, headers, b'' if req.method == 'HEAD' else data

    if old:
        import requests
        def fake(self, request, **kwargs):
            self.add_headers(request, **kwargs)
            r = requests.Response()
            r.status_code, headers, r._content = answer(request)
            r._content_consumed = True
            r.headers = requests.structures.CaseInsensitiveDict(headers)
            r.request, r.url = request, request.url
            return r
        requests.adapters.HTTPAdapter.send = fake
    else:
        import httpx2
        def fake(self, request):
            code, headers, data = answer(request)
            return httpx2.Response(code, headers=headers, stream=httpx2.ByteStream(data))
        httpx2.HTTPTransport.handle_request = fake

    role = 'champion' if old else 'challenger'
    policy = mod['Cooldown'](role, lambda: now[0], wait)
    undo = mod['install'](role, policy)
    assert Path(os.environ['HF_HUB_CACHE']) == cache
    api = hub.HfApi(endpoint=base, token=False)
    codes.extend([429,200])
    assert api.list_repo_refs('org/demo').branches == [] and now[0] == 22
    codes.append(429)
    assert hub.get_session().post(base).status_code == 429 and not codes
    partial = cache/'models--org--demo/blobs/etag.incomplete'
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b'a')
    args = dict(repo_id='org/demo',filename='weights.bin',token=False,endpoint=base)
    codes.extend([429,200,429,206 if old else 200])
    p = Path(hub.hf_hub_download(**args))
    assert cache in p.parents and p.read_bytes() == b'abc'
    assert log[-4:] == [('HEAD',None)]*2 + [('GET','bytes=1-' if old else None)]*2
    # Metadata can be rate-limited even after all file bytes arrived.
    codes.extend([429,200])
    refs = api.list_repo_refs('org/demo', repo_type='model' if old else 'kernel')
    assert refs.branches == [] and not codes and now[0] == 88
    # A second normal resolution may check metadata, but not refetch the blob.
    codes.append(200)
    before = len(log)
    assert Path(hub.hf_hub_download(**args)) == p
    assert all(method == 'HEAD' for method, _ in log[before:])
    codes.clear()
    assert Path(hub.hf_hub_download(**args,local_files_only=True)) == p
    codes.extend([429]*8)
    try:
        _http.http_backoff('GET', base)
    except mod['Throttled']:
        assert not codes
    else:
        raise AssertionError('exhaustion was swallowed')
    undo()
    return hub.__version__, len(log)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
        version, count = check(Path(tmp))
        assert 'HTTP 429 after 8 attempts' in out.getvalue()
    print('PASS', version, count, 'synthetic requests including simulated exhaustion')
