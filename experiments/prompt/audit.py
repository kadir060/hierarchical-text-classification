"""Validate Colab outputs against the private input bundle and rebuild reports."""
import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.prompt.compare import (ARMS, BUDGET, CONTEXT, MODEL, NAMES, REVISION,
                                        STRATEGIES, cost, decode, digest, table)
from experiments.prompt.policies import replay, validate_plan
from htc.datasets import load_dataset, require
from htc.evaluation import scores
from htc.methods.hieps import vote
from htc.methods.hieps_ss import subset_vote, keys
from experiments.prompt.strategy_selection import Study

ROOT = Path(__file__).resolve().parents[2]
VOTES = ('path_valid','majority')


def inputs(meta, folder, book):
    split = meta.get('split','smoke_10')
    require(split in ('smoke_10','pilot_100','holdout_100'),'Unknown split')
    arms = ARMS if split=='smoke_10' else (meta['arm'],)
    require(all(a in ARMS for a in arms),'Unknown arm')
    suffix = 'V4_Hybrid_smoke_10' if len(arms)==2 else split
    book = book or ROOT/f'results/HiEPS_{suffix}.ipynb'
    src = ''.join(json.loads(book.read_text())['cells'][3]['source'])
    payload = base64.b64decode(ast.literal_eval(ast.parse(src).body[-1].value.args[0]))
    tag = hashlib.sha256(payload).hexdigest()[:12]
    if len(arms)==1:
        tag += '-'+split+'-'+arms[0]
    expected = dict(model=MODEL,revision=REVISION,context=CONTEXT,max_new=BUDGET,
                    temperature=.5,seed=42,tag=tag)
    require(all(meta[k]==v for k,v in expected.items()),'Notebook or model mismatch')
    with ZipFile(io.BytesIO(payload)) as package:
        for name in NAMES:
            for rel in ['documents.jsonl','metadata.json','taxonomy.json',f'splits/{split}.json']:
                package.extract(name+'/'+rel,folder)
    return split,arms


def match(actual,expected):
    require(set(actual)==set(expected),'Inconsistent fields')
    for key,val in expected.items():
        ok = (math.isclose(float(actual[key]),val,rel_tol=1e-9,abs_tol=1e-9)
              if isinstance(val,float) else str(actual[key])==str(val))
        require(ok,'Mismatch in '+key)


def check_row(row,uid,arm,tree,read,cache,context=CONTEXT):
    require(row['document_id']==uid and set(row['strategies'])==set(STRATEGIES),uid)
    ids = []
    for key in STRATEGIES:
        multi = key.endswith('_all')
        version = 'V3' if multi and arm=='Hybrid' else 'V4'
        responses = row['strategies'][key]['output']['responses']
        require(responses,'Missing strategy calls')
        for i,raw in enumerate(responses):
            cid = f'{key}-{version}-{i}'
            ids.append(cid)
            if cid not in cache:
                cache[cid] = read(cid)
            rec = cache[cid]
            signature = dict(uid=uid,strategy=key,index=i,version=version,raw=raw,
                             seed=int(digest(f'42:{uid}:{key}:{i}')[:8],16))
            require(all(rec[k]==v for k,v in signature.items()),'Wrong call '+cid)
            accepted,strict,none = decode(raw,rec['codes'],multi)
            require(strict or version=='V3','Malformed V4')
            require((rec['malformed'],rec['empty'],rec['none'])==(not strict,not accepted,none),
                    'Wrong parser flags')
            require(0<rec['input_tokens']<=context-BUDGET and 0<rec['output_tokens']<=BUDGET
                    and rec['limit']==int(rec['output_tokens']==BUDGET)
                    and math.isfinite(rec['seconds']) and rec['seconds']>=0,'Bad resource count')
    require(ids==row['call_ids'],'Call order')
    match(row['cost'],cost([cache[k] for k in ids]))
    majority,path = vote(row['strategies'],tree)
    require(list(majority)==row['majority'] and list(path)==row['path_valid'],'Vote mismatch')


def subsets(docs,rows,tree,resources,masks=range(1,256)):
    for mask in masks:
        active = keys(mask)
        pairs = []
        for d,r in zip(docs,rows,strict=True):
            path = subset_vote(r['strategies'],tree,mask)[1]
            pairs.append((d.paths,[path] if path else []))
        yield dict(mask=mask,strategies=' '.join(active),**scores(pairs,tree),
                   seconds=sum(resources[k]['seconds'] for k in active),
                   calls=sum(resources[k]['calls'] for k in active))


def audit(archive,out,book=None,sweep=False,plan=None,ss_plan=None):
    reports = {k:[] for k in ('summary','unique_cost','documents','strategies','paired','subsets','adaptive')}
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        names = z.namelist()
        roots = [n[:-8] for n in names if n.split('/')[-1]=='run.json']
        require(len(roots)==1 and len(names)==len(set(names)),'Ambiguous ZIP')
        def read(key):
            return json.loads(z.read(roots[0]+key))
        require(read('errors.json')=={},'Partial run')
        meta = read('run.json')
        split,arms = inputs(meta,tmp,book)
        require(not sweep or split=='pilot_100','Selection is restricted to development')
        if plan is not None:
            require(split=='holdout_100','Use a frozen plan only on holdout')
            mask,order = validate_plan(plan,arms[0])
        require(ss_plan is None or split=='holdout_100','Frozen HiEPS-SS is holdout only')
        study = Study(meta,ss_plan) if split=='pilot_100' or ss_plan is not None else None
        override = {}
        if roots[0]+'context_override.json' in names:
            override = read('context_override.json')
            require(meta['tag']=='262ca8712281-holdout_100-V4' and override==dict(
                uid='interpress:303595006', context=32768,
                source_sha256='4338a26263a1f4764a5dc27d50c38d1cfa7dedbba5e6a6d97c4a2779b7a25391'),
                'Unknown context exception')
        baseline = {}
        if split=='smoke_10':
            with (ROOT/'experiments/smoke/six/ensemble.csv').open() as f:
                baseline = {r['dataset']:r for r in csv.DictReader(f) if r['method']=='path_valid'}
        for name in NAMES:
            data = load_dataset(Path(tmp)/name)
            docs = list(data.select(split))
            pairs = read(name+'/predictions.json')
            require(len(pairs)==len(docs),'Incomplete predictions')
            physical = []
            by_arm = {a:[] for a in arms}
            per_doc = {a:[] for a in arms}
            expected_files = set()
            for d,p in zip(docs,pairs,strict=True):
                uid = d.features.id
                prefix = name+'/'+digest(uid)+'/'
                cache = {}
                require(set(p)==set(arms),'Arm mismatch')
                for a in arms:
                    r = p[a]
                    check_row(r,uid,a,data.taxonomy,lambda k:read(prefix+k+'.json'),cache,
                              override['context'] if name=='interpress' and uid==override.get('uid') else CONTEXT)
                    records = [cache[k] for k in r['call_ids']]
                    by_arm[a].extend(records)
                    per_doc[a].append({k:cost([c for c in records if c['strategy']==k])
                                       for k in STRATEGIES})
                    reports['documents'].append(dict(dataset=name,arm=a,id_hash=digest(uid),
                        exact=int([r['path_valid']]==list(map(list,d.paths))),**r['cost']))
                if len(arms)==2:
                    for k in STRATEGIES:
                        if k.endswith('_single'):
                            require(p['V4']['strategies'][k]==p['Hybrid']['strategies'][k],'Single drift')
                physical.extend(cache.values())
                expected_files.update(roots[0]+prefix+k+'.json' for k in cache)
            require(expected_files=={n for n in names if n.startswith(roots[0]+name+'/')
                    and n.endswith('.json') and not n.endswith('/predictions.json')},'Unexpected calls')
            reports['unique_cost'].append(dict(dataset=name,**cost(physical)))
            pvv = {}
            for a in arms:
                rows = [p[a] for p in pairs]
                resources = {}
                for k in STRATEGIES:
                    resources[k] = cost([c for c in by_arm[a] if c['strategy']==k])
                    values = [(d.paths,r['strategies'][k]['output']['paths']) for d,r in zip(docs,rows)]
                    reports['strategies'].append(dict(dataset=name,arm=a,strategy=k,
                        **scores(values,data.taxonomy),**resources[k]))
                for method in VOTES:
                    values = [(d.paths,[r[method]] if r[method] else []) for d,r in zip(docs,rows)]
                    result = dict(dataset=name,arm=a,vote=method,outputs=8*len(rows),
                                  **scores(values,data.taxonomy),**cost(by_arm[a]))
                    reports['summary'].append(result)
                    if method=='path_valid':
                        pvv[a] = result
                if study:
                    def evaluate_mask(m):
                        return next(subsets(docs,rows,data.taxonomy,resources,[m]))
                    study.evaluate(name,docs,evaluate_mask,resources,reports)
                if split!='smoke_10':
                    reports['adaptive'].extend(dict(dataset=name,arm=a,**r)
                        for r in replay(docs,rows,data.taxonomy,per_doc[a],sweep))
                if plan is not None:
                    reports.setdefault('frozen_progressive',[]).extend(
                        dict(dataset=name,arm=a,**r) for r in replay(
                            docs,rows,data.taxonomy,per_doc[a],False,[('Progressive',order)]))
                    reports.setdefault('frozen_subset',[]).extend(
                        dict(dataset=name,arm=a,**r) for r in subsets(
                            docs,rows,data.taxonomy,resources,[mask]))
                if sweep:
                    reports['subsets'].extend(dict(dataset=name,arm=a,**r)
                        for r in subsets(docs,rows,data.taxonomy,resources))
            if len(arms)==2:
                v,h = pvv['V4'],pvv['Hybrid']
                wins = [tuple([p[a]['path_valid']]==list(map(list,d.paths)) for a in arms)
                        for d,p in zip(docs,pairs)]
                reports['paired'].append(dict(dataset=name,v4_only=wins.count((True,False)),
                    hybrid_only=wins.count((False,True)),both=wins.count((True,True)),
                    neither=wins.count((False,False)),hybrid_minus_v4_f1=h['micro_f1']-v['micro_f1'],
                    hybrid_minus_v4_seconds=h['seconds']-v['seconds'],
                    baseline_f1=baseline[name]['micro_f1'],baseline_seconds=baseline[name]['seconds']))
        for key in ('summary','unique_cost'):
            rows = list(csv.DictReader(io.StringIO(z.read(roots[0]+key+'.csv').decode())))
            for actual,expected in zip(rows,reports[key],strict=True):
                match(actual,expected)
    out.mkdir(parents=True,exist_ok=True)
    for key,rows in reports.items():
        if rows:
            table(out/(key+'.csv'),rows)
    if plan is not None:
        (out/'frozen.json').write_text(json.dumps(plan,indent=2))
    if study:
        target = out/('ss_plan.json' if study.fit else 'ss_applied.json')
        target.write_text(json.dumps(study.plan,indent=2)+'\n')
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    print(meta['tag'],len(reports['documents']),'verified arm-document pairs',out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--book',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--ss-plan',type=Path,help='Apply the frozen pilot HiEPS-SS selection to holdout')
    args = parser.parse_args()
    audit(args.archive,args.out or ROOT/'results'/args.archive.stem,args.book,args.sweep,
          json.loads(args.frozen.read_text()) if args.frozen else None,
          json.loads(args.ss_plan.read_text()) if args.ss_plan else None)
