"""Build a private Colab notebook using the sibling HiEPS pilot template."""
import json
import random
import hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
data = Path('data/processed/wos')
pilot = json.loads((data/'splits/pilot_100.json').read_text())['document_ids']
rows = {r['id']:r for r in map(json.loads,(data/'documents.jsonl').read_text().splitlines())}
def norm(uid):
    return ' '.join(rows[uid]['text'].casefold().split())

seen = set(map(norm,pilot))
pool = []
for uid in json.loads((data/'splits/test.json').read_text())['document_ids']:
    if norm(uid) not in seen:
        pool.append(uid)
        seen.add(norm(uid))
ids = random.Random(43).sample(pool,100)
assert len(pilot)==100 and not set(ids).intersection(pilot)
docs = [{k:rows[i][k] for k in ('id','text','language','paths')} for i in ids]
manifest = here/'holdout_ids.json'
if manifest.exists() and json.loads(manifest.read_text()) != ids:
    raise ValueError('Holdout changed')
manifest.write_text(json.dumps(ids,indent=2)+'\n')
book = json.loads(Path('../HiEPS/WOS100_Colab.ipynb').read_text())
cells = book['cells']
def source(i):
    return ''.join(cells[i]['source'])
def setcell(i,s):
    cells[i]['source']=s.splitlines(True)
    if cells[i]['cell_type']=='code':
        compile(s,str(i),'exec')
        cells[i].update(outputs=[],execution_count=None)

setcell(0,'# WOS holdout • 100 documents • seed 43\nPrivate notebook with source texts. Select A100 BF16 and run all. Results resume in Drive.')
setcell(3,source(3).replace('drive.mount("/content/drive")','drive.mount("/content/drive", force_remount=True)'))
setcell(5,'docs = '+repr(docs)+'\n'+source(5)[source(5).index('taxonomy = '):])
rev='cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8'
tag=hashlib.sha256((source(5)+source(6)+source(9)+rev).encode()).hexdigest()[:12]
s=source(8)
s=s[:s.index('wos100-bf16-')]+'holdout-'+tag+s[s.index('"',s.index('wos100-bf16-')):]
setcell(8,s.replace('model_info(model_id).sha',repr(rev)))
setcell(10,'## Complete the holdout and evaluate four preselected ensembles')
setcell(11,'run(100)')
sweep=(here/'sweep.py').read_text()
setcell(12,sweep[:sweep.index('def check')]+sweep[sweep.index('def votes'):sweep.index('def main')]+'''
def compare(docs, root):
    parents={i:v['parent'][0] for i,v in WOS_id2info.items() if v['parent']}
    gold=[tuple(d['paths'][0]) for d in docs]
    preds={}
    costs={}
    for k in KEYS:
        raw=[]
        cost=Counter()
        for i,d in enumerate(docs):
            record=json.loads((root/f"{i:03}_{k}.json").read_text())
            assert record['id']==d['id'] and record['strategy']==k
            raw.append(record['output'])
            for call in record['calls']:
                cost.update({x:call[x] for x in COSTS[1:]})
                cost['calls']+=1
        preds[k]=parse(*k.split('_'),raw)
        costs[k]=cost
    result=[]
    def items(x):
        return x if isinstance(x,list) else [x]
    for mask in (255,145,17,186):
        subset=[k for j,k in enumerate(KEYS) if mask & (1<<j)]
        paths=[]
        for i in range(len(docs)):
            pools=[[x for k in subset for x in items(preds[k][l][i])] for l in range(2)]
            paths.append(votes(pools,parents)[1])
        result.append(dict(mask=mask,**metrics(paths,gold,parents),
                           **{x:sum(costs[k][x] for k in subset) for x in COSTS}))
    write(root/'comparison.csv',result)
    return result

for row in compare(docs,root):
    print(row)
import shutil
print(shutil.make_archive(str(root),'zip',root))
''')
for i in range(len(cells)):
    setcell(i,source(i))
Path('results').mkdir(exist_ok=True)
Path('results/WOS_holdout_100.ipynb').write_text(json.dumps(book,ensure_ascii=False))
