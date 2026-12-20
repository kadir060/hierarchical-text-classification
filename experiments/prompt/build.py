"""Run from the shared checkout with python -m experiments.prompt.build."""
import base64
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.smoke.analyze_six import check_call, read
from htc.datasets import load_dataset, require
from htc.methods.hieps import HiEPS
from htc.methods.hieps.runtime import digest, MODEL, REVISION

HERE = Path(__file__).parent
ARCHIVE = Path('results/smoke-six-5dd0d5108b28.zip')
SHA = '6018e48858325dcaedad8e35f8afcf73035a6d63c039d06572b41f2445ef2fa7'
KEYS = ['path_single','path_all','bfs_single','dfs_single','flatten_single','flatten_all',
        'parent_single','parent_all']


def collect(z,root,name):
    data = load_dataset(Path('data/processed')/name)
    classifier = HiEPS(data.taxonomy,name)
    pool = []
    for i,doc in enumerate(data.select('smoke_10')):
        gold = doc.paths[0]
        def backend(uid,k,text):
            path = root+name+'/'+digest(uid)+'/'
            index = 0
            def current():
                return read(z,path+f'{k}_{index}.json')
            def ask(prompt):
                nonlocal index
                c = current()
                check_call(c,uid,k,index,prompt,text)
                codes = re.findall(r'(?m)^ *(?:L\d+ )?([PN]\d+) ',prompt)
                require(codes and len(codes)==len(set(codes)),'Menu error')
                if not k.startswith('parent') or index==0:
                    if k.startswith('parent'):
                        target = classifier.engine.codes[gold[:1]]
                    elif k.startswith('flatten'):
                        target = 'N'+str(gold[-1])
                    else:
                        target = classifier.engine.codes[gold]
                    pool.append(dict(key=f'{name}-{i}-{k}-{index}',dataset=name,doc=i,strategy=k,
                                     call=index,positive=target in codes,size=len(codes),seed=c['seed'],
                                     old_tokens=c['output_tokens'],old_seconds=c['seconds'],
                                     old_hash=digest(c['raw']),input_hash=digest(prompt),
                                     prompt=prompt,text=text,codes=codes,target=target))
                index += 1
                return c['raw']
            ask.fits = lambda p:current()['prompt_sha256']==digest(p)
            return ask
        classifier.predict(doc.features,backend)
    return pool


def choose(pool,dergi):
    selected = []
    # Fixed document/strategy rotation independent of response quality.
    for i,k in enumerate((KEYS[:6]+KEYS[:4]+KEYS[6:]*2) if dergi else KEYS):
        rows = [r for r in pool if r['doc']==i%10 and r['strategy']==k]
        pos = max((r for r in rows if r['positive']),key=lambda r:r['size'])
        selected.append(pos)
        if dergi and i<10:
            neg = [r for r in rows if not r['positive'] and r['size']>1]
            selected.append(min(neg,key=lambda r:abs(r['size']-pos['size'])))
    return selected


def sample():
    require(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==SHA,'Unexpected source')
    rows = []
    with ZipFile(ARCHIVE) as z:
        root, = [n[:-10] for n in z.namelist() if n.endswith('batch.json')]
        for name in ['dergipark_tr','dergipark_en','dbpedia','amazon','interpress']:
            rows.extend(choose(collect(z,root,name),name.startswith('dergipark')))
    require(len({r['key'] for r in rows})==len(rows)==72,'Unexpected selection')
    return rows


def package(rows,dest):
    files = {'runner.py':(HERE/'runner.py').read_bytes(),
             'sample.json':json.dumps(dict(model=MODEL,revision=REVISION,rows=rows),
                                      ensure_ascii=False).encode()}
    buffer = io.BytesIO()
    with ZipFile(buffer,'w') as z:
        for name,content in files.items():
            z.writestr(name,content,compress_type=ZIP_DEFLATED)
    payload = base64.b64encode(buffer.getvalue()).decode()
    cells = []
    def cell(src,md=False):
        c = dict(cell_type='markdown' if md else 'code',metadata={},source=src.splitlines(True))
        if not md:
            compile(src,'cell','exec')
            c.update(outputs=[],execution_count=None)
        cells.append(c)

    cell("""# HiEPS · Prompt deneyi · V0–V4
A100 GPU seç ve tüm hücreleri çalıştır. Drive erişimini onayla. Başka dosya gerekmiyor.
72 sabit örnek × 5 sürüm. Model bir kez yüklenir. Her çağrı Drive'a yazılır.
Kesintide aynı notebook ve GPU türüyle yeniden başlat. Bu dosya özel veri içerir.""",True)
    cell("""import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError('BF16 destekli A100 seç.')
free = torch.cuda.mem_get_info()[0]/2**30
print(torch.cuda.get_device_name(), round(free,2),'GiB')
if free<35:
    raise RuntimeError('En az 35 GiB boş GPU belleği gerekiyor.')""")
    cell('## 1 · Gömülü deney paketi',True)
    cell('import base64\npayload=base64.b64decode('+repr(payload)+')')
    cell("""from pathlib import Path
import io, json, tempfile, subprocess, sys, hashlib
from zipfile import ZipFile
work = Path(tempfile.mkdtemp())
with ZipFile(io.BytesIO(payload)) as z:
    for f in ('runner.py','sample.json'):
        (work/f).write_bytes(z.read(f))
rows = json.loads((work/'sample.json').read_text())['rows']
assert len(rows)==72 and sum(r['positive'] for r in rows)==52
tag = hashlib.sha256((work/'runner.py').read_bytes()+(work/'sample.json').read_bytes()).hexdigest()[:12]
print(tag, len(rows), 'örnek, 360 üretim')""")
    cell('## 2 · Drive ve kurulum',True)
    cell("""from google.colab import drive
drive.mount('/content/drive',force_remount=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3','accelerate>=1,<2'])
base = Path('/content/drive/MyDrive/HiEPS')
out = base/('prompts-'+tag)
print(out)""")
    cell('## 3 · Üretim ve ZIP',True)
    cell("""with subprocess.Popen([sys.executable,'-u','runner.py',str(base)],cwd=work,
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout:
        print(line,end='',flush=True)
    if proc.wait():
        raise RuntimeError('Üretim durdu. Hata mesajını kontrol et.')
import pandas as pd
summary = pd.read_csv(out/'summary.csv')
assert summary[summary.dataset=='ALL'].n.sum()==360
display(summary[summary.dataset=='ALL'])
print('Tamamlandı:',str(out)+'.zip')""")
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,cells=cells,
        metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python'))),
        ensure_ascii=False))
    print(dest, hashlib.sha256(files['runner.py']+files['sample.json']).hexdigest()[:12])


if __name__=='__main__':
    rows = sample()
    with (HERE/'manifest.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=[k for k in rows[0] if k not in ('text','codes','prompt','target')],
                           extrasaction='ignore',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    package(rows,Path('results/HiEPS_prompt_V0_V4.ipynb'))
