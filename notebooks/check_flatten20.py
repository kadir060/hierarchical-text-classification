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
size = len(refs)
docs = list(load_dataset('data').select(f'controlled_{size}'))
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
base = work.parent/'out'
tag = '2fb4a624b775' if size==20 else 'test'
with contextlib.redirect_stdout(io.StringIO()):
    result = run(work,base,tag,{},Archive)
    assert result[0]['reference_matches']==size
    assert len(set(generated))==len(generated)==(240 if size==20 else 120)
    assert run(work,base,tag,{},lambda: 1/0)==result
with ZipFile(base/f'flatten{size}-{tag}.zip') as z:
    assert len(z.namelist())==size*12+3 and not z.testzip()
    rows=list(csv.DictReader(io.StringIO(z.read('calls.csv').decode())))
    assert len(rows)==size*12
print('F0',result[0]['seconds'],result[0]['micro_f1'],result[0]['exact'])
print(size,len(generated),'simulated calls, 0 additional generations on restart')
"""

def check(size,tmp):
    cells = json.loads((ROOT/f'results/HiEPS_Flatten_All_WOS{size}.ipynb').read_text())['cells']
    scope = {}
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':
            code = compile(''.join(cell['source']),'cell','exec')
            if i in (3,4):
                exec(code,scope)
    with ZipFile(ROOT/'results/wos100_qwen14b_results.zip') as z:
        work = Path(tmp)/f'work{size}'
        scope['work'].rename(work)
        for ref in scope['refs']:
            i = ref['index']
            call = json.loads(z.read(f'{i:03}_flatten_all.json'))['calls'][0]
            assert call.pop("seed")==ref["seed"]
            (work/f'{i}.json').write_text(json.dumps(call))
        subprocess.run([sys.executable,'-c',CHECK],cwd=work,check=True)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        check(20,tmp)
        if (ROOT/'results/HiEPS_Flatten_All_WOS30.ipynb').exists():
            check(30,tmp)
