"""Exercise the embedded runner with archived replies, never a GPU."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from build_colab import ROOT

CHECK = """
from runner import *
import contextlib
import io

work = Path.cwd()
refs = json.loads(Path('refs.json').read_text())
model = WOS(load_dataset('data').taxonomy)
docs = list(load_dataset('data').select('controlled_20'))
lookup = {r['seed']: (r,d) for r,d in zip(refs,docs)}
generated = []
class Archive:
    def generate(self,v,msg,labels,seed):
        r,d = lookup[seed]
        if v=='F0':
            original = []
            model.generate('flatten','all',lambda p: original.append(p) or 'test')
            assert msg==[dict(role='user',content=x) for x in
                         (original[0],d.features.text.replace('\\n',' '))]
        generated.append((seed,v))
        return json.loads(Path(str(r['index'])+'.json').read_text())
with contextlib.redirect_stdout(io.StringIO()):
    result = run(work,work/'out','test',{},Archive)
    assert result[0]['reference_matches']==20
    assert len(set(generated))==len(generated)==240
    assert run(work,work/'out','test',{},lambda: 1/0)==result
with ZipFile('out/flatten20-test.zip') as z:
    assert len(z.namelist())==243 and not z.testzip()
    rows=list(csv.DictReader(io.StringIO(z.read('calls.csv').decode())))
    assert len(rows)==240
print('F0',result[0]['seconds'],result[0]['micro_f1'],result[0]['exact'])
print('240 simulated calls, 20 F0 matches, 0 additional generations on restart')
"""

if __name__=='__main__':
    cells = json.loads((ROOT/'results/HiEPS_Flatten_All_WOS20.ipynb').read_text())['cells']
    scope = {}
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':
            code = compile(''.join(cell['source']),'cell','exec')
            if i in (3,4):
                exec(code,scope)
    with TemporaryDirectory() as tmp, ZipFile(ROOT/'results/wos100_qwen14b_results.zip') as z:
        work = Path(tmp)/'work'
        scope['work'].rename(work)
        for ref in scope['refs']:
            i = ref['index']
            call = json.loads(z.read(f'{i:03}_flatten_all.json'))['calls'][0]
            assert call.pop("seed")==ref["seed"]
            (work/f'{i}.json').write_text(json.dumps(call))
        subprocess.run([sys.executable,'-c',CHECK],cwd=work,check=True)
