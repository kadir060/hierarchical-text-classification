"""Validate the WOS30 export, including the recorded A100 migration."""
import ast
import base64
import csv
import hashlib
import io
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.wos100.controlled.runner import (VERSIONS, STRATEGIES, WOS, analyze, messages,
                                                  MODEL, REVISION, digest, parse)
from experiments.wos100.sweep import load, votes, metrics
from htc.datasets import load_dataset, require

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
TAG = '863e57305200'


def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    book = json.loads((ROOT/'results/HiEPS_Flatten_All_WOS30.ipynb').read_text())
    source = ''.join(book['cells'][3]['source'])
    payload = base64.b64decode(ast.literal_eval(ast.parse(source).body[-1].value.args[0]))
    require(hashlib.sha256(payload).hexdigest()[:12]==TAG,'Notebook mismatch')
    with TemporaryDirectory() as tmp, ZipFile(io.BytesIO(payload)) as bundle:
        for k in ('documents.jsonl','metadata.json','taxonomy.json','splits/controlled_30.json'):
            bundle.extract('data/'+k,tmp)
        data = load_dataset(Path(tmp)/'data')
        refs = json.loads(bundle.read('refs.json'))
        require(bundle.read('runner.py')==(HERE/'runner.py').read_bytes(),'Runner changed')
    docs = list(data.select('controlled_30'))
    engine = WOS(data.taxonomy)
    labels = engine.levels[1]
    roots = [engine.names[engine.parent(k)] for k in engine.leaves]
    with (HERE/'manifest30.csv').open() as f:
        manifest = list(csv.DictReader(f))
    with ZipFile(ROOT/'results/wos100_qwen14b_results.zip') as original:
        order,gold,parents,saved,_ = load(original,ROOT/'data/processed/wos')
        omitted = []
        for d,r,m in zip(docs,refs,manifest,strict=True):
            i = r['index']
            c = json.loads(original.read(f'{i:03}_flatten_all.json'))['calls'][0]
            require(all(str(r[k])==v for k,v in m.items()) and order[i]==d.features.id==r['id']
                    and d.paths[0]==gold[i] and r['seed']==c['seed'] and r['hash']==digest(c['raw']),
                    'Unmatched baseline')
            others = [k for k in STRATEGIES if k!='flatten_all']
            require(all(tuple(map(tuple,r['others'][k]))==saved[i,k] for k in others),'Vote drift')
            omitted.append(votes([[x for k in others for x in saved[i,k][l]] for l in (0,1)],parents)[1])
    omit = metrics(omitted,[d.paths[0] for d in docs],parents)
    archive = ROOT/f'results/flatten30-{TAG}.zip'
    print('SHA256',hashlib.sha256(archive.read_bytes()).hexdigest())
    records,files = {},{}
    with ZipFile(archive) as z:
        require(z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==364,'ZIP integrity')
        root, = [n[:-8] for n in z.namelist() if n.endswith('/run.json') or n=='run.json']
        def read(n):
            return json.loads(z.read(root+n))
        meta = read('run.json')
        migration = read('gpu_transition.json')
        before = migration['previous_environment']
        require(meta==dict(before,gpu=migration['new_gpu']) and meta['tag']==TAG and
                meta['model']==MODEL and meta['revision']==REVISION and meta['max_new_tokens']==1000
                and meta['temperature']==.5 and meta['greedy']=='F6' and meta['shuffle']==42,'Run drift')
        old = set(migration['previous_completed_calls'])
        jobs = [(i,v) for i in range(30) for v in VERSIONS]
        random.Random(42).shuffle(jobs)
        for i,v in jobs:
            ref = refs[i]
            name = f"{ref['index']:03}_{v}.json"
            files[ref['index'],v] = name
            c = read(name)
            msg = messages(v,labels,roots,docs[i].features.text)
            require(c['version']==v and c['uid']==ref['id'] and c['seed']==ref['seed']
                    and c['prompt_hash']==digest(json.dumps(msg)) and 0<c['output_tokens']<=1000
                    and c['limit']==(c['output_tokens']==1000) and 0<c['seconds']<math.inf
                    and c['input_tokens']>0,'Bad checkpoint '+name)
            if v=='F0':
                require(digest(c['raw'])==ref['hash'] and c['input_tokens']==ref['input_tokens'],'F0 drift')
            records[i,v] = c
        require(len(set(files.values()))==360 and len(old)==migration['completed_count']==210
                and old==set(list(files.values())[:210]),'Transition mismatch')
        rows,summary = analyze(records,docs,refs,engine)
        for name,expected in [('calls',rows),('summary',summary)]:
            actual = csv.DictReader(io.StringIO(z.read(root+name+'.csv').decode()))
            for a,b in zip(actual,expected,strict=True):
                for k,val in b.items():
                    require(math.isclose(float(a[k]),val,abs_tol=1e-9) if isinstance(val,float)
                            else str(val)==a[k],f'{name} mismatch {k}')
    for r in rows:
        r['gpu'] = before['gpu'] if files[r['index'],r['version']] in old else meta['gpu']
    for s in summary:
        group = [r for r in rows if r['version']==s['version']]
        s['shorter'] = sum(r['delta_tokens']<0 for r in group)
        s['longer'] = sum(r['delta_tokens']>0 for r in group)
        s['token_saving_pct'] = 100*(1-s['output_tokens']/summary[0]['output_tokens'])
        for size,gpu in [(40,before['gpu']),(80,meta['gpu'])]:
            g = [r for r in group if r['gpu']==gpu]
            s[f'n_{size}'] = len(g)
            s[f'seconds_{size}'] = sum(r['seconds'] for r in g)
    print('seconds',sum(r['seconds'] for r in rows))
    invalid = []
    for i in range(30):
        fields,_ = parse(records[i,'F7']['raw'],'F7')
        invalid.extend((j==len(fields)-1,records[i,'F7']['limit'],any(x.startswith(v) for x in labels))
                       for j,v in enumerate(fields) if v not in labels)
    print('F7 terminal, capped, prefix',set(invalid),len(invalid))
    require(all(all(flags) for flags in invalid),'Unexpected F7 violation')
    # Post hoc parser sensitivity. Do not replace the strict F5 result.
    recovered = dict(records)
    for i in range(30):
        call = records[i,'F5']
        raw = call['raw'].strip()
        values,end = json.JSONDecoder().raw_decode(raw)
        require(isinstance(values,list) and all(isinstance(v,str) for v in values),'F5 prefix')
        recovered[i,'F5'] = dict(call,raw=raw[:end])
    _,alternate = analyze(recovered,docs,refs,engine)
    f5 = next(r for r in alternate if r['version']=='F5')
    print('Omit',omit,'F5 first array',f5)
    write('sensitivity30.csv',[
        dict(control='omit',micro_f1=omit['micro'],exact=round(30*omit['exact'])),
        dict(control='F5_first_array',micro_f1=f5['micro_f1'],exact=f5['exact'])])
    write('summary30.csv',summary)
    write('calls30.csv',rows)


if __name__=='__main__':
    main()
