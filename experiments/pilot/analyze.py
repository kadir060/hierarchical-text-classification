"""Offline development analysis. Reads only the archived V4 pilot and its audit."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from experiments.prompt.audit import ROOT, inputs
from experiments.prompt.compare import NAMES, STRATEGIES, digest
from experiments.prompt.diagnose import trace
from experiments.prompt.policies import ORDER, route
from htc.datasets import load_dataset, require
from htc.methods.hieps import HiEPS
from htc.methods.hieps_ss import keys, subset_vote

OUT = Path(__file__).parent
SRC = ROOT/'results/pilot_v4'
TAG = 'compare-efeab424db79-pilot_100-V4'
BEST = ('flatten_single','parent_single','bfs_single','path_single','dfs_single')
STATIC = {'Full':255,'214':214,'212':212,'216':216,'Parents':192,'Singles':93,'No flatten all':223}
ADAPT = {'A2':('A2',ORDER),'A3':('A3',ORDER),'AP':('Progressive',ORDER),
         'AP tuned':('Progressive',BEST)}
METHODS = [*STATIC,'SS',*ADAPT]


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def frontier(rows):
    high=-1
    for r in sorted(rows,key=lambda t:(t['seconds'],-t['micro'])):
        if r['micro']>high:
            yield r
            high=r['micro']


def grid():
    grouped=defaultdict(list)
    index={}
    for file in ('subsets','adaptive'):
        with (SRC/(file+'.csv')).open() as f:
            for r in csv.DictReader(f):
                key=r['mask'] if file=='subsets' else r['policy']+' '+r['order']
                row=dict(dataset=r['dataset'],key=key,micro=float(r['micro_f1']),
                         seconds=float(r['seconds']),exact=int(r['exact']))
                grouped[r['dataset']].append(row)
                index[r['dataset'],key]=row
    for n in NAMES:
        require(len(grouped[n])==377,'Incomplete grid')
    for r in grouped['wos']:
        items=[index[n,r['key']] for n in NAMES]
        grouped['mean'].append(dict(dataset='mean',key=r['key'],
            micro=sum(x['micro'] for x in items)/6,seconds=sum(x['seconds'] for x in items),
            exact=sum(x['exact'] for x in items)))
    write('frontier',[r for rows in grouped.values() for r in frontier(rows)])
    write('common',grouped['mean'])
    winners=[]
    for name,rows in grouped.items():
        for family,items in [('static',[r for r in rows if r['key'].isdigit()]),
                             ('progressive',[r for r in rows if r['key'].startswith('Progressive')])]:
            best=max(items,key=lambda r:(r['micro'],-r['seconds']))
            winners.append(dict(family=family,**best))
    write('winners',winners)
    return index


def collect(z,tmp,plan):
    def read(k):
        return json.loads(z.read(TAG+'/'+k))
    meta=read('run.json')
    require(meta['split']=='pilot_100' and meta['arm']=='V4' and plan['source']==meta['tag'],'Wrong study')
    inputs(meta,tmp,None)
    cases,errors,confusions,routing,exits=[],[],[],[],[]
    arrays={}
    for name in NAMES:
        data=load_dataset(Path(tmp)/name)
        docs=list(data.select('pilot_100'))
        pairs=read(name+'/predictions.json')
        require(len(docs)==len(pairs)==100,name)
        if name=='dergipark_tr':
            paired=[(d.features.id,d.paths) for d in docs]
        if name=='dergipark_en':
            require(paired==[(d.features.id,d.paths) for d in docs],'Unpaired')
        tree=data.taxonomy
        model=HiEPS(tree,'wos_codes' if name=='wos' else name)
        masks=dict(STATIC,SS=plan['masks'][name]['255'])
        counts=Counter()
        confusion=Counter()
        menus=defaultdict(Counter)
        stages=defaultdict(Counter)
        values=defaultdict(list)
        def label(p):
            return ' > '.join(data.nodes[k].name for k in p) or '(empty)'
        for i,(d,pair) in enumerate(zip(docs,pairs)):
            row=pair['V4']
            g,=d.paths
            require(row['document_id']==d.features.id,'Changed order')
            prefix=name+'/'+digest(d.features.id)+'/'
            calls={k:read(prefix+k+'.json') for k in row['call_ids']}
            stats=trace(model,d,row,calls.__getitem__)
            times=Counter()
            for c in calls.values():
                times[c['strategy']]+=c['seconds']
            paths=[tuple(path) for s in row['strategies'].values() for path in s['output']['paths']]
            for k,r in stats.items():
                menus[k].update(r)
                options=row['strategies'][k]['output']['paths']
                menus[k].update(proposed=int(list(g) in options),options=len(options))
            full=tuple(row['path_valid'])
            root=full[:1]==g[:1]
            hit=full==g
            if not hit:
                confusion[label(g),label(full)]+=1
            counts.update(root=int(root),exact=int(hit),absent=int(g not in paths),
                          offered_lost=int(g in paths and not hit),abstained=int(not full),
                          wrong_root=int(bool(full) and not root),below_root=int(root and not hit))
            cases.append(dict(dataset=name,index=i,gold=label(g),prediction=label(full),
                              exact=int(hit),offered=int(g in paths),root=int(root),
                              proposals=len(set(paths)),calls=len(calls),seconds=sum(times.values())))
            for m in METHODS:
                if m in masks:
                    selected=keys(masks[m])
                    pred=subset_vote(row['strategies'],tree,masks[m])[1]
                else:
                    pred,selected=route(row,*ADAPT[m])
                pred=tuple(pred)
                if m=='Full':
                    require(pred==full,'Vote mismatch')
                secs=sum(times[k] for k in selected)
                values[m].append([2*len(set(g)&set(pred)),len(set(g))+len(set(pred)),
                                  int(pred==g),secs,int(pred!=full),int(not pred)])
                if m in ADAPT:
                    stages[m,len(selected)].update(n=1,exact=int(pred==g),seconds=secs,
                        gains=int(pred==g and not hit),losses=int(hit and pred!=g))
        arrays[name]=np.array([values[m] for m in METHODS],dtype=float)
        errors.append(dict(dataset=name,**counts))
        for (g,p),n in confusion.most_common():
            confusions.append(dict(dataset=name,gold=g,prediction=p,n=n))
        for key,r in menus.items():
            routing.append(dict(dataset=name,strategy=key,**{k:r[k] for k in
                ('calls','shown','first_hit','hits','negative','negative_none','proposed','options')}))
        for (m,stage),r in sorted(stages.items()):
            exits.append(dict(dataset=name,method=m,stage=stage,**r))
    for k,v in [('cases',cases),('errors',errors),('confusions',confusions),
                ('routing',routing),('exits',exits)]:
        write(k,v)
    return arrays


def summarize(arrays,index,plan):
    rng=np.random.default_rng(42)
    results=[]
    all_scores=[]
    all_boot=[]
    for n in NAMES:
        a=arrays[n]
        sums=a.sum(axis=1)
        score=sums[:,0]/sums[:,1]
        for j,m in enumerate(METHODS):
            key=(str(STATIC[m]) if m in STATIC else str(plan['masks'][n]['255']) if m=='SS'
                 else ADAPT[m][0]+' '+' '.join(ADAPT[m][1]))
            ref=index[n,key]
            require(np.allclose([score[j],sums[j,2],sums[j,3]],
                                [ref['micro'],ref['exact'],ref['seconds']]),'Replay drift '+n+m)
        if n!='dergipark_en':
            weights=rng.multinomial(100,[.01]*100,size=10000)
        ratios=(weights@a[:,:,0].T)/(weights@a[:,:,1].T)
        all_scores.append(score)
        all_boot.append(ratios)
    for n,score,boot,a in list(zip(NAMES,all_scores,all_boot,arrays.values()))+[
            ('mean',np.mean(all_scores,0),np.mean(all_boot,0),np.concatenate(list(arrays.values()),axis=1))]:
        for j,m in enumerate(METHODS):
            delta=boot[:,j]-boot[:,0]
            lo,hi=np.percentile(delta*100,[2.5,97.5])
            hit=a[j,:,2]
            base=a[0,:,2]
            secs=a[j,:,3].sum()
            results.append(dict(dataset=n,method=m,micro_pct=round(score[j]*100,4),
                delta_pp=round(100*(score[j]-score[0]),4),lo=round(lo,3),hi=round(hi,3),
                exact=int(hit.sum()),gains=int((hit>base).sum()),losses=int((hit<base).sum()),
                changed=int(a[j,:,4].sum()),abstain=int(a[j,:,5].sum()),minutes=round(secs/60,3),
                saved_pct=round(100*(1-secs/a[0,:,3].sum()),3)))
    write('comparison',results)


if __name__=='__main__':
    archive=ROOT/'results'/(TAG+'.zip')
    require(hashlib.sha256(archive.read_bytes()).hexdigest()=='80794e97803ec66cc9b474a8063df9138837ee43394467ff284b6f0ae9c65ca2','Pilot ZIP drift')
    plan=json.loads((SRC/'ss_plan.json').read_text())
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        summarize(collect(z,tmp,plan),grid(),plan)
