"""Offline contracts: no Drive, GPU, model weights, service or credentials."""
import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import wave

import run


class Contracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / 'in'
        self.src.mkdir()
        self.wav = self.src / 'sample.wav'
        with wave.open(str(self.wav), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', ''))
            audio.writeframes(bytes(16000 * 2 * 4))

    def test_frozen_inputs(self):
        for tier in run.PINS:
            self.assertEqual(set(run.program(tier)), {2,10,14,16,18,20,22,24,25})
        (self.root / 'notebooks').mkdir()
        (self.root / 'notebooks/ratear-v7-large.ipynb').write_bytes(b'{}')
        with self.assertRaises(ValueError):
            run.cells('large', self.root)
        with self.assertRaises(ValueError):
            run.once('twice twice', 'twice', 'once')

    def test_locks(self):
        locks = []
        for key in ('champion','challenger'):
            lines = (run.HERE / (key + '.lock')).read_text().splitlines()
            pins = dict(line.split('==') for line in lines)
            self.assertEqual(len(pins),len(lines))
            self.assertEqual(pins['torch'], pins['torchaudio'])
            self.assertEqual(pins['torch'], '2.8.0')
            locks.append(pins)
        self.assertEqual(locks[0]['torchvision'], '0.23.0')
        self.assertNotIn('whisperx',locks[1])
        self.assertNotEqual(locks[0]['huggingface-hub'],locks[1]['huggingface-hub'])
        self.assertEqual(locks[1]['transformers'],'5.27.1')

    def test_audio(self):
        samples = run.decode(str(self.wav))
        self.assertEqual((str(samples.dtype),samples.shape),('float32',(64000,)))

    def test_transport(self):
        engines = run.Engines(sys.executable,'large')
        self.addCleanup(engines.close)
        # Real Python child and socket; replace only the worker's inference functions.
        child = self.root / 'fake.py'
        child.write_text('import socket,sys,json\ns=socket.socket(fileno=int(sys.argv[-1]))\n'
                         'for line in s.makefile("rb"):\n'
                         ' m,a,k=json.loads(line)\n'
                         ' if m=="third_engine_for_items": reply=[[1,[{"third_text":"yes"}]],None]\n'
                         ' else: reply=[a[0],"mock"]\n'
                         ' s.sendall(json.dumps(reply).encode()+b"\\n")\n')
        with patch.object(run,'__file__',str(child)):
            items = [{}]
            self.assertEqual(engines.call('third_engine_for_items','audio',items),1)
            self.assertEqual(items,[{'third_text':'yes'}])
            self.assertEqual(engines.call('_judge_generate','line\nß','other'),'line\nß')
            self.assertEqual(engines.judge,'mock')
            engines.close()
            engines.close()

    def test_worker(self):
        a,b = socket.socketpair()
        with a,b:
            a.sendall(b'["cohere_transcribe",["test"],{}]\n')
            a.shutdown(socket.SHUT_WR)
            fake = {'_judge':{'name':None},'cohere_transcribe':lambda x: {'text':x}}
            with patch.object(run,'namespace',return_value=fake):
                run.worker('large',b.detach())
            self.assertEqual(json.loads(a.recv(1024)),[{'text':'test'},None])

    def test_tiers(self):
        for tier in run.PINS:
            with self.subTest(tier=tier), contextlib.redirect_stdout(io.StringIO()):
                self.exercise(tier)

    def exercise(self,tier):
        small = tier == 'normal'
        cuda = Obj(is_available=lambda:True, empty_cache=lambda:None,
                   get_device_capability=lambda:(7,5) if small else (8,0),
                   get_device_properties=lambda _:Obj(total_memory=(16 if small else 40)*1024**3))
        torch = Obj(cuda=cuda, bfloat16='bf', float16='fp')
        seen = []
        def diar(model_name, token, device):
            self.assertEqual(model_name['pipeline']['params']['clustering'],'VBxClustering')
            self.assertEqual(model_name['pipeline']['params']['plda']['subfolder'],'plda')
            return lambda *a,**k: Obj(itertracks=lambda **kw:[(Obj(start=0,end=4),0,'S0')])
        def writer(fmt, folder):
            def save(result,path,opts):
                dest = Path(folder) / (Path(path).stem + '.' + fmt)
                dest.write_text(json.dumps(result) if fmt=='json' else 'subtitle')
            return save
        def asr(*args,**kwargs):
            return dict(language='en',segments=[dict(start=0.,end=1.,text='one',speaker='S0',
                     words=[dict(word='one',start=0.,end=1.)])])
        wx = Obj(load_audio=run.decode, load_model=lambda *a,**k:Obj(transcribe=asr),
                 assign_word_speakers=lambda d,r:r, load_align_model=lambda **k:(None,None),align=asr)
        modules = {'torch':torch, 'whisperx':wx,'whisperx.diarize':Obj(DiarizationPipeline=diar),
                   'whisperx.utils':Obj(get_writer=writer)}
        def infer(engine,name,*a,**kw):
            seen.append(name)
            if name=='cohere_transcribe':
                if small:
                    self.assertEqual(kw['windows'],[(1.,4.)])
                return dict(text='two',words=[dict(text='two',start=2.1 if small else .1,end=2.6 if small else .6)])
            if name=='nemotron_diarize':
                return []
            if name=='third_engine_for_items':
                a[1][0]['third_text']='two'
                return 1
            if name=='_judge_generate':
                return json.dumps(dict(hybrid='two',escalated=False,reason=''))
            self.fail(name)
        out = self.root / tier
        with patch.dict(sys.modules,modules), patch.dict(run.os.environ,HF_TOKEN='offline'), patch.object(run.Engines,'call',infer):
            ns = run.namespace(run.program(tier),tier)
            self.assertEqual(ns['inference_dtype'],'fp' if small else 'bf')
            self.assertEqual(ns['JUDGE_MODEL']==ns['JUDGE_FALLBACK_MODEL'],small)
            run.transcribe(sys.executable,tier,self.src,out)
            with self.assertRaises(FileExistsError):
                run.transcribe(sys.executable,tier,self.src,out)
            self.assertIn('cohere_transcribe',seen)
            self.assertEqual('_judge_generate' in seen,tier!='turbo')
            self.assertEqual('third_engine_for_items' in seen,tier=='large')
            self.assertEqual('nemotron_diarize' in seen,tier!='turbo')
            (out / f'sample_v7-{tier}.srt').unlink()
            with self.assertRaises(FileNotFoundError):
                run.validate(out,['sample.wav'],tier)


if __name__ == '__main__':
    unittest.main()
