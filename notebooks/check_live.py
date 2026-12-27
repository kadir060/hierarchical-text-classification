"""Offline smoke test of the generated notebook in a clean Python process."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
cells=[ ''.join(c['source']) for c in json.loads((root/'results/Strata_Live_HiEPS.ipynb').read_text())['cells']
        if c['cell_type']=='code']
for src in cells:
    compile(src,'cell','exec')
with TemporaryDirectory() as folder:
    test=Path(folder)/'check.py'
    test.write_text(cells[1].split('subprocess.check_call')[0]+cells[2]+'''
from types import SimpleNamespace
from htc.app.live import POLICIES
class Fake:
    def encode(self,args):
        return SimpleNamespace(shape=(1,100))
    def generate(self,*args):
        return dict(raw='["NONE"]',input_tokens=100,output_tokens=3,limit=0,seconds=.5)
strata_gpu=Fake()
'''+cells[4]+'''
for n in NAMES:
    for m in POLICIES:
        r=infer(n,trees[n],text,m,strata_gpu)
        assert r['execution']['calls']>0
        assert len(r['methods'])==(6 if m=='all' else 1)
print('42 dataset-policy checks passed')
import types
google=types.ModuleType('google.colab')
google.output=SimpleNamespace(register_callback=lambda *args:None,serve_kernel_port_as_iframe=lambda *args,**kwargs:None)
sys.modules['google.colab']=google
'''+cells[5]+'''
assert predict_live('interpress',text,'AP tuned').data['execution']['calls']>0
assert 'error' in predict_live('invalid',text,'AP tuned').data
print('Callback OK')
'''+cells[6]+'''
import urllib.request
assert json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/research'))['live']
strata_server.should_exit=True
strata_thread.join(5)
print('Embedded UI OK')
''')
    subprocess.run([sys.executable,'-I',str(test)],cwd=folder,check=True)
