"""Replay WOS HiEPS subsets from a Colab archive. Python 3.11+, no inference."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

KEYS = ('path_single','path_all','bfs_single','dfs_single',
        'flatten_single','flatten_all','parent_single','parent_all')
COSTS = ('calls','seconds','input_tokens','output_tokens','limit')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(z, folder):
    check(len(z.namelist()) == len(set(z.namelist())), 'Duplicate archive member')
    order = json.loads((folder/'splits/pilot_100.json').read_text())['document_ids']
    source = {r['id']:r for r in map(json.loads,(folder/'documents.jsonl').read_text().splitlines())}
    docs = list(map(json.loads,z.read('documents.jsonl').splitlines()))
    check(len(set(order)) == 100 and [d['id'] for d in docs] == order, 'Sample order')
    for d in docs:
        check(all(d[k]==source[d['id']][k] for k in ('paths','text','language')),d['id'])
    nodes = json.loads((folder/'taxonomy.json').read_text())['nodes']
    ids = {n['name']:n['id'] for n in nodes}
    parents = {n['id']:n['parents'][0] for n in nodes if n['parents']}
    check(len(ids)==141 and len(parents)==134,'WOS label count')
    gold = [tuple(d['paths'][0]) for d in docs]
    saved = {}
    for r in csv.DictReader(io.StringIO(z.read('predictions.csv').decode())):
        i,k = int(r['index']),r['method']
        check((i,k) not in saved and (ids[r['gold_L1']],ids[r['gold_L2']])==gold[i],'Gold alignment')
        saved[i,k] = tuple(tuple(ids[x] if x!='INVALID' else -1 for x in r[field].split('|'))
                           for field in ('pred_L1','pred_L2'))
    costs = {k:Counter() for k in KEYS}
    details = iter(csv.DictReader(io.StringIO(z.read('inference_details_100.csv').decode())))
    for i,uid in enumerate(order):
        for k in KEYS:
            r=json.loads(z.read(f'{i:03}_{k}.json'))
            check(r['id']==uid and r['strategy']==k and (i,k) in saved,'Prediction alignment')
            for c in r['calls']:
                line=next(details)
                check(int(line['document'])==i and line['strategy']==k and
                      math.isclose(float(line['seconds']),c['seconds']) and
                      all(int(line[key])==c[key] for key in ('input_tokens','output_tokens'))
                      and str(c['limit'])==line['limit'],'Call metadata')
                costs[k].update({key:c[key] for key in COSTS[1:]})
                costs[k]['calls']+=1
    check(next(details,None) is None and len(saved)==1000,'Unexpected export size')
    return order, gold, parents, saved, costs


def votes(pooled, parents):
    a,b = [Counter(x for x in layer if x!=-1) or Counter({-1:1}) for layer in pooled]
    mv = (max(a,key=a.get),max(b,key=b.get))
    # HiEPS tools.py select_consistent_pathL2, including first maximum tie resolution.
    # If all parent votes are missing, abstain rather than indexing a missing node.
    options = ((i,j) for i in a if i!=-1 for j in b if j==-1 or parents.get(j)==i)
    def score(pair):
        i,j=pair
        x,y=a[i]/a.total(), b[j]/b.total() if j!=-1 else 0.01
        return x*y*y
    return mv,max(options,key=score,default=(-1,-1))


def metrics(pred,gold,parents):
    tp,den=Counter(),Counter()
    example=exact=valid=l1=l2=0
    for (a,b),(x,y) in zip(pred,gold,strict=True):
        hits={a,b}-{ -1 }
        correct=hits & {x,y}
        tp.update(correct)
        den.update(hits)
        den.update([x,y])
        example+=2*len(correct)/(len(hits)+2)
        exact+=int((a,b)==(x,y))
        valid+=int(parents.get(b)==a)
        l1+=a==x
        l2+=b==y
    n=len(gold)
    return dict(micro=2*tp.total()/den.total(),macro=sum(2*v/den[k] for k,v in tp.items())/141,
                example=example/n,l1=l1/n,l2=l2/n,exact=exact/n,valid=valid/n)


def write(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(archive, folder, out):
    out.mkdir(exist_ok=True,parents=True)
    with ZipFile(archive) as z:
        order,gold,parents,saved,costs=load(z,folder)
    results={'pvv':[],'mv':[]}
    with (out/'decisions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mask','id','gold1','gold2','mv1','mv2','pvv1','pvv2'])
        for mask in range(1,256):
            subset=[k for j,k in enumerate(KEYS) if mask & (1<<j)]
            cost={key:sum(costs[k][key] for k in subset) for key in COSTS}
            preds={'mv':[],'pvv':[]}
            for i,uid in enumerate(order):
                pools=[[v for k in subset for v in saved[i,k][l]] for l in range(2)]
                mv,pvv=votes(pools,parents)
                preds['mv'].append(mv)
                preds['pvv'].append(pvv)
                w.writerow([mask,uid,*gold[i],*mv,*pvv])
                if mask==255:
                    for k,p in [('majority',mv),('path_valid',pvv)]:
                        check(tuple((x,) for x in p)==saved[i,k],f'Baseline mismatch: {uid}')
            for mode,p in preds.items():
                results[mode].append(dict(mask=mask,strategies='+'.join(subset),
                                          **metrics(p,gold,parents),**cost))
    for mode,rows in results.items():
        top=-1
        for row in sorted(rows,key=lambda r:(r['seconds'],-r['micro'])):
            row['frontier']=int(row['micro']>top)
            top=max(top,row['micro'])
        write(out/f'{mode}.csv',rows)
    write(out/'single_direct.csv',[dict(strategy=k,**metrics([tuple(v[0] for v in saved[i,k])
          for i in range(100)],gold,parents)) for k in KEYS if k.endswith('single')])
    print('SHA256',hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('--folder',type=Path,default=Path('data/processed/wos'))
    cli.add_argument('--out',type=Path,default=Path('results/wos100_sweep'))
    main(**vars(cli.parse_args()))
