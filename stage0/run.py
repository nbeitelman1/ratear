"""Colab compatibility harness. Source of truth: unchanged release notebooks."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def _sibling(name):
    """Load a stdlib-only stage0 sibling module by path (works under -I)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
PINS = {'large': '9c6f365544500ea46915b2f1f5da604bacd75846',
        'normal': 'c5ecb0cea901b1effee74f74f4c2ce7c283880f6',
        'turbo': '607c1ce0a1eb9720d580cb672ee02e78db04edc0'}
CALLS = ('cohere_transcribe', 'nemotron_diarize', 'third_engine_for_items', '_judge_generate')


_CELLS_CACHE = {}


def cells(tier, root=HERE.parent):
    key = (tier, str(root))
    if key not in _CELLS_CACHE:
        raw = (root / 'notebooks' / f'ratear-v7-{tier}.ipynb').read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        if blob != PINS[tier]:
            raise ValueError('Expected unmodified v7.2 ' + tier)
        _CELLS_CACHE[key] = [''.join(c['source']) for c in json.loads(raw)['cells']]
    return list(_CELLS_CACHE[key])


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Notebook adapter mismatch: ' + old)
    return text.replace(old, new)


def program(tier):
    c = cells(tier)
    # Mount and Colab Secrets belong in the parent kernel, not either venv.
    c[10] = c[10].split('from google.colab import drive')[0]
    c[14] = once(c[14], 'DiarizationPipeline(token=', 'DiarizationPipeline(model_name=community, token=')
    c[14] = once(c[14], 'speechbrain.inference.speaker import', 'speechbrain.inference.classifiers import')
    c[14] = once(c[14], 'REF_PATH = os.path.join', 'REF_PATH = selected_refs or os.path.join')
    c[18] = once(c[18], 'return whisperx.load_audio(fpath)', 'return decode(fpath)')
    c[18] = once(c[18], '"/content/_cohere_in.wav"', 'scratch_wav')
    c[18] = once(c[18], 'proc.decode(outputs.sequences)', 'proc.decode(outputs.sequences, skip_special_tokens=True)')
    c[18] = once(c[18], '            continue\n        for w in words:', '            raise\n        for w in words:')
    # Stage 0 never searches personal Drive recursively. Only a selected exam is visible.
    c[22] = once(c[22], '_glob.glob("/content/drive/MyDrive/**/" + PERSONAL_CONFIG["exam_file_name"], recursive=True)', 'exam_hits')
    c[25] = once(c[25], '"/content/_v7_links"', 'scratch_links')
    for i in (18, 20):
        c[i] = c[i].replace('_t.bfloat16', 'inference_dtype')
    return {i: compile(c[i], f'{tier}:cell-{i}', 'exec') for i in (2,10,14,16,18,20,22,24,25)}


def decode(path):
    """Equivalent to whisperx.audio.load_audio in the other interpreter."""
    import numpy as np
    data = sp.check_output(['ffmpeg','-v','error','-nostdin','-threads','0','-i',path,'-f','s16le',
                            '-ac','1','-acodec','pcm_s16le','-ar','16000','-'])
    return np.frombuffer(data, np.int16).astype(np.float32) / 32768.0


def environment(python):
    env = os.environ.copy()
    env.setdefault('RATEAR_BASE_LD',env.get('LD_LIBRARY_PATH',''))
    libs = sorted(Path(python).parents[1].glob('lib/python*/site-packages/nvidia/*/lib'))
    env['LD_LIBRARY_PATH'] = os.pathsep.join([str(d) for d in libs] + [env['RATEAR_BASE_LD']]).rstrip(':')
    env.update(PYANNOTE_METRICS_ENABLED='0', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    return env


def execute(code, ns, *indices):
    for i in indices:
        exec(code[i], ns)


def namespace(code, tier):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA runtime')
    ns = dict(torch=torch, os=os, gc=gc, math=math, json=json, SR=16000, device='cuda',
              HF_TOKEN=os.environ['HF_TOKEN'], decode=decode, inference_dtype=(
              torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16))
    execute(code, ns, 2, 10)
    if ns['_TIER'] != tier:
        raise RuntimeError('Tier mismatch')
    if torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
        ns['BATCH_SIZE'] = 4
        ns['JUDGE_MODEL'] = ns['JUDGE_FALLBACK_MODEL']
    execute(code, ns, 18, 20)
    return ns


def worker(tier, fd):
    code = program(tier)
    ns = namespace(code, tier)
    with socket.socket(fileno=fd) as sock, sock.makefile('rb') as inp, tempfile.TemporaryDirectory() as tmp:
        ns['scratch_wav'] = str(Path(tmp) / 'cohere.wav')
        for line in inp:
            method, args, kwargs = json.loads(line)
            if method not in CALLS:
                raise ValueError('Invalid worker operation')
            result = ns[method](*args, **kwargs)
            if method == 'third_engine_for_items':
                expected = sum(x['kind'] in ('disagreement','insert') for x in args[1])
                if result != expected:
                    raise RuntimeError('Third engine did not process all requested windows')
                result = [result, args[1]]
            sock.sendall(json.dumps([result, ns['_judge']['name']], allow_nan=False).encode() + b'\n')


class Engines:
    """An inherited local socket, not a web service. One challenger family at a time."""
    def __init__(self, python, tier):
        self.python, self.tier = python, tier
        self.proc = self.active = self.judge = None

    def close(self):
        if self.proc is not None:
            self.reader.close()
            self.sock.close()
            try:
                self.proc.wait(timeout=15)
            except sp.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = self.active = None

    def call(self, method, *args, **kwargs):
        try:
            if method != self.active:
                self.close()
                self.sock, child = socket.socketpair()
                with child:
                    self.proc = sp.Popen([self.python, '-I', '-u', __file__, 'worker', self.tier, str(child.fileno())],
                                         env=environment(self.python), pass_fds=(child.fileno(),))
                self.reader = self.sock.makefile('rb')
                self.active = method
            self.sock.sendall(json.dumps([method,args,kwargs], allow_nan=False).encode() + b'\n')
            result, judge = json.loads(self.reader.readline())
        except (OSError, TypeError, ValueError) as exc:
            self.close()
            raise SystemExit('Inference worker failed: ' + method) from exc
        if method == '_judge_generate':
            if not judge or (self.judge and self.judge != judge):
                raise SystemExit('Judge changed during the run')
            self.judge = judge
        if method == 'third_engine_for_items':
            result, updated = result
            args[1][:] = updated
        return result


def validate(folder, files, tier):
    for name in files:
        base = Path(name).stem + '_v7-' + tier
        required = ['.txt','.srt','.json','_stats.json']
        if tier != 'turbo':
            required.append('.judge-log.md')
        for ext in required:
            if not (folder / (base + ext)).stat().st_size:
                raise RuntimeError('Empty output: ' + ext)
        result = json.loads((folder / (base + '.json')).read_text())
        stats = json.loads((folder / (base + '_stats.json')).read_text())
        if result['v7']['tier'] != tier or result['v7']['run_stats'] != stats or not result['segments']:
            raise RuntimeError('Incomplete v7 output')
        if tier != 'turbo' and not any('start' in w for s in result['segments'] for w in s.get('words', [])):
            raise RuntimeError('Missing word times')


def annotate_integrity(output):
    """v8 7.3, additive: if a judge packet JSON sits in the output folder,
    write its integrity-annotated twin (<name>.integrity.json) beside it —
    meaning-flip risk, ghost-speech suspects and token junk per item.
    Existing outputs are never modified."""
    mod = _sibling('integrity')
    kinds = ('disagreement', 'insert', 'champion_only')
    for path in sorted(output.glob('*.json')):
        if path.name == '_stage0_checkpoint.json' or path.stem.endswith('.integrity'):
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        items = data.get('items') if isinstance(data, dict) else data
        if not isinstance(items, list) or not items:
            continue
        if not all(isinstance(x, dict) and x.get('kind') in kinds for x in items[:5]):
            continue
        annotated, summary = mod.annotate_packet(items)
        target = output / (path.stem + '.integrity.json')
        target.write_text(json.dumps({'source': path.name, 'summary': summary,
                                      'items': annotated}, ensure_ascii=False, indent=1))
        print('Integrity flags written:', target.name, summary)


def transcribe(python, tier, source, output, refs=None, exam=None):
    from functools import partial
    code = program(tier)
    ns = namespace(code, tier)
    files = sorted(p.name for p in source.iterdir() if p.is_file() and p.suffix.lower() in
                   {'.mp3','.m4a','.wav','.mp4','.aac','.ogg','.flac','.wma','.mov'})
    if not files or len({Path(p).stem.casefold() for p in files}) != len(files):
        raise ValueError('Need audio files with distinct stems')
    if exam and (tier != 'large' or not exam.is_file()):
        raise ValueError('Select an existing exam only with Large')
    # v8 7.4 checkpoint/resume: a restart against the same output folder and
    # identical inputs resumes instead of failing on exist_ok=False. A
    # checkpoint recorded for different inputs aborts the run untouched.
    ckpt = _sibling('checkpoint')
    store = ckpt.CheckpointStore(output)
    fp = ckpt.input_fingerprint(source, tier, {'refs': str(refs) if refs else None,
                                               'exam': str(exam) if exam else None})
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if store.begin(fp, tier) == 'mismatch':
            raise ValueError('Output folder holds a checkpoint for different inputs; '
                             'refusing to resume: ' + str(output))
        if store.is_complete():
            validate(output, files, tier)
            print('Checkpoint: outputs already complete for these inputs; nothing to redo')
            return
        print('Checkpoint: resuming an interrupted run in', output)
    else:
        store.begin(fp, tier)
    ns.update(IN_DIR=str(source), OUT_DIR=str(output), files=files, ENABLE_SONG_ID=False,
              community=json.loads((HERE / 'community.json').read_text()), selected_refs=refs,
              exam_hits=[str(exam)] if exam else [])
    engines = Engines(python, tier)
    for key in CALLS:
        ns[key] = partial(engines.call, key)
    for key in ('free_cohere','free_nemotron','free_third_engine','free_judge'):
        ns[key] = engines.close

    import time as _time

    def staged(name, *indices):
        t0 = _time.monotonic()
        execute(code, ns, *indices)
        store.mark_stage(name, {'seconds': round(_time.monotonic() - t0, 2)})
    try:
        with tempfile.TemporaryDirectory() as links:
            ns['scratch_links'] = links
            staged('setup', 14, 16)
            if refs and (not ns['speaker_refs'] or ns['embedder'] is None):
                raise RuntimeError('Requested ECAPA matching unavailable')
            staged('champion_pass', 24)
            if tier != 'turbo':
                for key in ('model','diarize_model','embedder'):
                    ns.pop(key, None)
                gc.collect()
                ns['torch'].cuda.empty_cache()
            staged('judge_exam', 22)
            if exam and not (output / 'judge_exam_results.json').is_file():
                raise RuntimeError('Requested exam unavailable')
            engines.close()
            staged('pass2_judge_write', 25)
            validate(output, files, tier)
            print('Outputs checked:', len(files), 'actual judge:', engines.judge or 'not invoked')
            if engines.judge and engines.judge != ns['JUDGE_MODEL']:
                raise RuntimeError('Unplanned fallback; do not accept this run')
            annotate_integrity(output)
            store.finish()
    finally:
        engines.close()


def probe(role):
    import torch, torchaudio
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    print(role, sys.version, torch.__version__, torchaudio.__version__, torch.cuda.get_device_name())
    if role == 'champion':
        import torchvision, torchcodec, whisperx.asr, whisperx.alignment, nltk, jiwer
        from speechbrain.inference.classifiers import EncoderClassifier
        from pyannote.audio.pipelines.clustering import VBxClustering
        from whisperx.diarize import DiarizationPipeline
        from torchcodec.decoders import AudioDecoder
        if not nltk.download('punkt_tab', quiet=True, raise_on_error=True):
            raise RuntimeError('Missing alignment resource')
    else:
        import bitsandbytes, soundfile, soxr, accelerate
        from torchaudio.functional import forced_align, merge_tokens
        from transformers import (CohereAsrV2Processor, Nemotron3DiarizationProcessor,
                                  Wav2Vec2Processor, Qwen2ForCausalLM)


def install(uv, workspace):
    if not all(shutil.which(x) for x in ['ffmpeg','ffprobe']):
        raise RuntimeError('FFmpeg and ffprobe required')
    for role in ('champion','challenger'):
        venv = workspace / role
        py = venv / 'bin/python'
        sp.run([uv,'--no-config','venv','--python','3.12',str(venv)], check=True)
        pip = [uv,'--no-config','pip']
        sp.run(pip + ['sync','--python',str(py),'--only-binary',':all:',str(HERE / (role + '.lock'))], check=True)
        sp.run(pip + ['check','--python',str(py)], check=True)
        sp.run([py,'-I','-u',__file__,'probe',role], env=environment(py), check=True)


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    if cmd in ('run', 'worker'):
        # Isolated Python (-I) does not put this directory on sys.path.
        import runpy
        role = 'champion' if cmd == 'run' else 'challenger'
        runpy.run_path(str(HERE / 'hub_load.py'))['install'](role)
    if cmd == 'worker':
        worker(args[0], int(args[1]))
    elif cmd == 'probe':
        probe(*args)
    elif cmd == 'install':
        install(args[0], Path(args[1]))
    elif cmd == 'run':
        p = argparse.ArgumentParser()
        p.add_argument('tier', choices=PINS)
        p.add_argument('source', type=Path)
        p.add_argument('output', type=Path)
        p.add_argument('--refs', type=Path)
        p.add_argument('--exam', type=Path)
        opt = p.parse_args(args)
        transcribe(Path(sys.prefix).parent / 'challenger/bin/python', **vars(opt))
    else:
        raise SystemExit('Unexpected command')
