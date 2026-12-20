"""Exercise private bundles and resume without CUDA, network or Drive."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from build_colab import ROOT

MOCK = """
import compare as c
from types import SimpleNamespace
class Fake:
    def encode(self,args):
        return SimpleNamespace(shape=(1,100))
    def generate(self,*args):
        return dict(raw='["NONE"]',input_tokens=100,output_tokens=3,limit=0,seconds=1.)
class Resume(Fake):
    def generate(self,*args):
        raise AssertionError('Unexpected generation')
for factory in [Fake,Resume]:
    c.run(c.Path('mock'),TAG,dict(gpu='simulation'),factory,**options)
"""


def check(filename,arm):
    cells=json.loads(filename.read_text())['cells']
    scope={'ARM':arm}
    for cell in cells:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'cell','exec')
    for i in (3,4):
        exec(''.join(cells[i]['source']),scope)
    work=scope['work']
    options=dict(split=scope['split'],arms=(arm,)) if arm else {}
    tag=scope['tag']
    script=f'TAG={tag!r}\noptions={options!r}\n'+MOCK
    with TemporaryDirectory() as tmp:
        target=Path(tmp)/'package'
        work.rename(target)
        subprocess.run([sys.executable,'-c',script],cwd=target,check=True,stdout=subprocess.DEVNULL)
        archive=target/'mock'/f'compare-{tag}.zip'
        if 'audit' in sys.argv:
            flags = []
            if scope.get('split')=='pilot_100':
                flags = ['--sweep']
            elif scope.get('split')=='holdout_100':
                plan = target/'plan.json'
                plan.write_text(json.dumps(dict(arm=arm,mask=17,order=[
                    'path_single','dfs_single','flatten_single','bfs_single','parent_single'])))
                flags = ['--frozen',str(plan)]
            subprocess.run([sys.executable,'-m','experiments.prompt.audit',str(archive),
                            '--out',str(target/'audit')]+flags,cwd=ROOT,check=True)
        print(filename.name,tag,'resume OK',flush=True)


if __name__=='__main__':
    for name,arm in [('V4_Hybrid_smoke_10',None),('pilot_100','Hybrid'),('holdout_100','V4')]:
        check(ROOT/f'results/HiEPS_{name}.ipynb',arm)
