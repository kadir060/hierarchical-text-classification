"""Explore Progressive order only. Run from the project root."""
import csv
import json
from itertools import permutations
from math import fsum
from pathlib import Path
from zipfile import ZipFile

from hypotheses import ORDER, folds, interval, route
from sweep import COSTS, KEYS, check, load, metrics, votes

HERE = Path(__file__).resolve().parent
OUT = HERE/'orders'


def export(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def label(order):
    return ' '.join(k.split('_')[0] for k in order)


def choose(rows, ref, tolerance):
    eligible = [r for r in rows if r['micro'] >= ref['micro']-tolerance-1e-12
                and r['exact'] >= ref['exact'] and r['valid'] >= ref['valid']]
    return min(eligible, key=lambda r:(r['seconds'], -r['micro'], r['order']), default=ref)


def main():
    OUT.mkdir(exist_ok=True)
    folder = Path('data/processed/wos')
    costs = {}
    with ZipFile('results/wos100_qwen14b_results.zip') as z:
        ids,gold,parents,saved,_ = load(z,folder)
        lengths = [len(json.loads(r)['text'].split()) for r in z.read('documents.jsonl').splitlines()]
        for i in range(len(ids)):
            for k in KEYS:
                calls = json.loads(z.read(f'{i:03}_{k}.json'))['calls']
                costs[i,k] = dict(calls=len(calls), **{x:sum(c[x] for c in calls) for x in COSTS[1:]})
    indices = range(len(ids))
    base = [tuple(v[0] for v in saved[i,'path_valid']) for i in indices]

    def record(i, keys, path):
        return (path or base[i],len(keys),
                {x:fsum(costs[i,k][x] for k in keys) for x in COSTS})

    runs = {'Original':[record(i,KEYS,None) for i in indices]}
    for order in permutations(ORDER):
        runs[label(order)] = [record(i,*route(i,'Progressive',saved,parents,order)) for i in indices]

    def score(name, sample):
        records = [runs[name][i] for i in sample]
        pred = [r[0] for r in records]
        return dict(order=name,**metrics(pred,[gold[i] for i in sample],parents),
                    **{x:fsum(r[2][x] for r in records) for x in COSTS},
                    **{f'n{n}':sum(r[1]==n for r in records) for n in (2,3,4,5,8)},
                    fallback_seconds=fsum(r[2]['seconds'] for r in records if r[1]==8))

    names = list(runs)[1:]
    ref = score('Original',indices)
    rows = sorted([score(n,indices) for n in names],key=lambda r:(r['seconds'],r['order']))
    export('all.csv',rows)
    print('Reference',ref)
    print('Current',score(label(ORDER),indices))
    print('Fastest', rows[0], 'Best F1', max(rows,key=lambda r:r['micro']))
    check(len(rows)==120 and all(r['n4']==0 for r in rows),'Unexpected stage count')
    print('Unique profiles',len({tuple(r.values())[1:] for r in rows}))
    selected = ['Original',label(ORDER)]
    cv = []
    for tol in (0,.01):
        winner = choose(rows,ref,tol)['order']
        if winner not in selected:
            selected.append(winner)
        tag = f'CV-{tol}'
        runs[tag] = [None]*len(ids)
        for f,(train,test) in enumerate(folds(len(ids))):
            train_ref = score('Original',train)
            picked = choose([score(n,train) for n in names],train_ref,tol)
            key = picked['order']
            for i in test:
                runs[tag][i] = runs[key][i]
            cv.append(dict(policy=tag,fold=f,train_micro=picked['micro'],
                           train_reference=train_ref['micro'],test_reference=score('Original',test)['micro'],
                           **score(key,test)))
        selected.append(tag)
    export('folds.csv',cv)
    summary = []
    for name in selected:
        r = score(name,indices)
        lo,hi = interval([p for p,n,c in runs[name]],base,gold)
        summary.append(dict(**r,saved=1-r['seconds']/ref['seconds'],low=lo,high=hi))
        print(name,r['micro'],r['exact'],r['seconds'],r['calls'],lo,hi)
    export('summary.csv',summary)
    nodes = {r['id']:r['name'] for r in json.loads((folder/'taxonomy.json').read_text())['nodes']}
    groups = []
    for name in dict.fromkeys([label(ORDER),choose(rows,ref,0)['order']]):
        rec = runs[name]
        def group(kind,key,s):
            early = [i for i in s if rec[i][1]<8]
            groups.append(dict(order=name,group=kind,value=key,count=len(s),early=len(early),
                exact_early=sum(rec[i][0]==gold[i] for i in early),
                exact_total=sum(rec[i][0]==gold[i] for i in s),
                mean_strategies=sum(rec[i][1] for i in s)/len(s),
                mean_seconds=score(name,s)['seconds']/len(s)))
        for x in sorted(set(g[0] for g in gold)):
            group('gold_parent',nodes[x],[i for i in indices if gold[i][0]==x])
        ordered = sorted(indices,key=lengths.__getitem__)
        for j in range(0,100,25):
            s = ordered[j:j+25]
            group('words',f'{lengths[s[0]]}-{lengths[s[-1]]}',s)
        for n in (2,3,5,8):
            s = [i for i in indices if rec[i][1]==n]
            if s:
                group('stage',n,s)
    export('groups.csv',groups)
    # Secondary analysis: freeze the winning order, vary only fallback membership.
    key = choose(rows,ref,0)['order']
    extra = []
    for added in [(), ('parent_all',), ('parent_all','path_all'), ('parent_all','path_all','flatten_all')]:
        subset = tuple(k for k in KEYS if k in ORDER or k in added)
        name = 'singles' + ''.join('+'+k for k in added)
        runs[name] = []
        for i,(p,n,c) in enumerate(runs[key]):
            if n < 8:
                runs[name].append((p,n,c))
                continue
            pooled = [[x for k in subset for x in saved[i,k][l]] for l in range(2)]
            runs[name].append(record(i,subset,votes(pooled,parents)[1]))
        row = score(name,indices)
        lo,hi = interval([p for p,n,c in runs[name]],base,gold)
        for field in ('n2','n3','n4','n5','n8','fallback_seconds'):
            del row[field]
        extra.append(dict(**row,saved=1-row['seconds']/ref['seconds'],low=lo,high=hi))
    check(runs[name]==runs[key],'Full fallback mismatch')
    export('fallback.csv',extra)



if __name__=='__main__':
    main()
