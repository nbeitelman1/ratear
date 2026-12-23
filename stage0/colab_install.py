"""Stage 0 installer for a fresh Colab session. Run via runpy from the notebook.

Do not import either ML stack into the host interpreter. Diagnostic output is
for the local notebook only; no uploads, log files, or environment dumps.
"""
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess as sp
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
PYTHON = '3.12.13'
UV = '0.11.33'
RELEASES = 'https://github.com/astral-sh/python-build-standalone/releases/download'
ROLES = ('champion', 'challenger')


def clean_env():
    # Host Python, pip, uv and notebook secrets must not configure either venv.
    allow = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'LD_LIBRARY_PATH',
             'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'CUDA_HOME',
             'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE',
             'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY')
    env = {k: os.environ[k] for k in allow if k in os.environ}
    env.update(UV_HTTP_TIMEOUT='180', UV_HTTP_RETRIES='1', UV_CONCURRENT_DOWNLOADS='3',
               UV_NO_PROGRESS='1', UV_NO_CONFIG='1', PIP_CONFIG_FILE=os.devnull,
               PIP_DISABLE_PIP_VERSION_CHECK='1', PYANNOTE_METRICS_ENABLED='0',
               HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
               NLTK_DATA=str(Path.home() / 'nltk_data'))
    return env


def redact(text):
    text = re.sub(r'(?i)https?://\S+', '<url>', text)
    text = re.sub(r'(?i)(?:authorization|bearer|password|token|secret|api[_-]?key)\s*[:= ]\s*.*', '<redacted>', text)
    text = re.sub(r'\b(?:hf_|ghp_|github_pat_|sk-)[\w-]+', '<redacted>', text)
    return text.replace(str(Path.home()) + '/', '~/')


def step(label, command, env, cwd=None):
    # File descriptor inheritance alone does not forward output to IPython.
    print(f'\n[START] {label}', flush=True)
    start = monotonic()
    try:
        proc = sp.Popen(command, cwd=cwd, env=env, stdout=sp.PIPE, stderr=sp.STDOUT,
                        encoding='utf-8', errors='replace', bufsize=1, start_new_session=True)
    except OSError as exc:
        raise RuntimeError(f'[FAIL] {label}: {exc.strerror}') from None
    try:
        with proc.stdout:
            for line in proc.stdout:
                print(redact(line.rstrip()), flush=True)
        status = proc.wait()
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()
        raise
    elapsed = monotonic() - start
    if status:
        reason = f'signal {-status}' if status < 0 else f'exit {status}'
        raise RuntimeError(f'[FAIL] {label}: {reason} after {elapsed:.1f}s. See local output above.')
    print(f'[OK] {label} ({elapsed:.1f}s)', flush=True)


def packages(work, env):
    work = Path(work).resolve()
    uv = work / 'tools/bin/uv'
    if any((work / x).exists() for x in ('tools', *ROLES)):
        raise RuntimeError('Start again at the bootstrap cell with a fresh work directory')
    print('Host', sys.version.split()[0], 'free GiB', shutil.disk_usage(work).free // 2**30, flush=True)
    for exe in ('ffmpeg', 'ffprobe'):
        step('host/' + exe, [exe, '-version'], env)
    step('bootstrap/uv', [sys.executable, '-I', '-m', 'pip', 'install', '--no-deps',
                          '--only-binary=:all:', '--target', work/'tools', 'uv==' + UV], env)
    step('bootstrap/uv-version', [uv, '--version'], env)
    step('bootstrap/managed-python', [uv, 'python', 'install', '--no-bin', '--mirror', RELEASES, PYTHON], env)
    for role in ROLES:
        dest = work / role
        py = dest / 'bin/python'
        step(role + '/venv', [uv, 'venv', '--managed-python', '--no-python-downloads',
                              '--python', PYTHON, dest], env)
        step(role + '/interpreter', [py, '-I', '-c',
             'import sys;print(sys.version);sys.exit(int(sys.version.split()[0] != ' + repr(PYTHON) + ' or sys.prefix == sys.base_prefix))'], env)
        step(role + '/sync', [uv, 'pip', 'sync', '--python', py, '--only-binary', ':all:',
                              ROOT / (role + '.lock')], env)
        step(role + '/check', [uv, 'pip', 'check', '--python', py], env)


def probe(role, part):
    from importlib import import_module
    def load(name, *symbols):
        print('[IMPORT]', role, name, *symbols, flush=True)
        mod = import_module(name)
        for attr in symbols:
            getattr(mod, attr)
        return mod
    if role not in ROLES or part not in ('libraries', 'cuda'):
        raise ValueError('Unexpected probe')
    torch = load('torch')
    print('Python', sys.version.split()[0], 'torch', torch.__version__, 'built for CUDA', torch.version.cuda)
    if part == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; select a fresh GPU runtime')
        print('GPU:', torch.cuda.get_device_name(), 'capability:', torch.cuda.get_device_capability())
        torch.ones(1, device='cuda').add_(1)
        torch.cuda.synchronize()
        return
    load('torchaudio')
    if role == 'champion':
        load('torchvision')
        load('torchcodec.decoders', 'AudioDecoder')
        load('whisperx.asr')
        load('whisperx.alignment')
        load('whisperx.diarize', 'DiarizationPipeline')
        load('speechbrain.inference.classifiers', 'EncoderClassifier')
        load('pyannote.audio.pipelines.clustering', 'VBxClustering')
        load('jiwer')
        nltk = load('nltk')
        print('[RESOURCE] nltk/punkt_tab', flush=True)
        target = Path(os.environ['NLTK_DATA'])
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not nltk.download('punkt_tab', download_dir=str(target), quiet=True, raise_on_error=True):
            raise RuntimeError('Missing alignment resource')
        nltk.data.load('tokenizers/punkt_tab/english.pickle').tokenize('Ready. Check.')
    else:
        for name in ('soundfile', 'soxr', 'accelerate', 'bitsandbytes'):
            load(name)
        load('torchaudio.functional', 'forced_align', 'merge_tokens')
        for name in ('CohereAsrV2Processor', 'Nemotron3DiarizationProcessor', 'Wav2Vec2Processor', 'Qwen2ForCausalLM'):
            load('transformers', name)


def runtime_env(py):
    base = clean_env()
    native = runpy.run_path(str(ROOT/'run.py'))['environment'](py)
    for key in ('RATEAR_BASE_LD', 'LD_LIBRARY_PATH'):
        base[key] = native[key]
    return base


def check(work, role, part):
    py = Path(work) / role / 'bin/python'
    step(role + '/' + part, [py, '-I', '-u', __file__, role, part], runtime_env(py))


def offline(work):
    py = Path(work) / 'champion/bin/python'
    step('contracts/offline', [py, '-B', '-m', 'unittest', 'discover', '-s', 'stage0', '-v'],
         runtime_env(py), cwd=ROOT.parent)


def install(work):
    packages(work, clean_env())
    for role in ROLES:
        check(work, role, 'libraries')
    offline(work)
    for role in ROLES:
        check(work, role, 'cuda')
    print('SETUP PASSED. Synthetic inference still required.', flush=True)
    return Path(work) / 'champion/bin/python'


if __name__ == '__main__':
    probe(*sys.argv[1:])
