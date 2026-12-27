"""Fixed V4 holdout comparisons. No search or re-fitting."""
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from experiments.prompt.audit import ROOT, audit, inputs
from experiments.prompt.compare import NAMES, digest
from experiments.prompt.policies import ORDER, route
from htc.datasets import load_dataset, require
from htc.methods.hieps_ss import keys, subset_vote

OUT = Path(__file__).parent
PILOT = OUT.parent / 'pilot'
ARCHIVE = ROOT/'results/compare-262ca8712281-holdout_100-V4-recovered.zip'
METHODS = ('Full', 'SS', 'AP', 'AP tuned', '212', '214')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/(name+'.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def controls(ss, plans, tmp):
    refs = {}
    for mask, plan in plans.items():
        out = tmp/mask
        audit(ARCHIVE, out, plan=plan, ss_plan=ss)
        for r in read(out/'frozen_subset.csv'):
            refs[r['dataset'],mask] = r
    for r in read(out/'ss_summary.csv'):
        if r['initial_mask']=='255':
            refs[r['dataset'],'Full' if r['method']=='full' else 'SS'] = r
    for r in read(out/'adaptive.csv'):
        if r['policy']=='Progressive':
            refs[r['dataset'],'AP'] = r
    for r in read(out/'frozen_progressive.csv'):
        refs[r['dataset'],'AP tuned'] = r
    return refs


def collect(z, tmp, ss, plans):
    def get(name):
        return json.loads(z.read(name))
    split, _ = inputs(get('run.json'),tmp,None)
    require(split=='holdout_100' and not get('errors.json'), 'Incomplete holdout')
    orders = {'AP': ORDER, 'AP tuned': tuple(plans['212']['order'])}
    arrays, exits, ids = {}, [], {}
    for name in NAMES:
        data = load_dataset(tmp/name)
        docs = list(data.select(split))
        ids[name] = [(d.features.id,d.paths) for d in docs]
        masks = {'Full':255,'SS':ss['masks'][name]['255'],'212':212,'214':214}
        values = {m:[] for m in METHODS}
        counts = Counter()
        for d,p in zip(docs,get(name+'/predictions.json'),strict=True):
            row = p['V4']
            gold, = d.paths
            full = tuple(row['path_valid'])
            prefix = name+'/'+digest(d.features.id)+'/'
            calls = [get(prefix+k+'.json') for k in row['call_ids']]
            for m in METHODS:
                if m in orders:
                    pred, selected = route(row,'Progressive',orders[m])
                    counts[m,len(selected)] += 1
                else:
                    selected = keys(masks[m])
                    pred = subset_vote(row['strategies'],data.taxonomy,masks[m])[1]
                pred = tuple(pred)
                require(m!='Full' or full==pred, 'Baseline mismatch')
                used = [c for c in calls if c['strategy'] in selected]
                values[m].append([2*len(set(gold)&set(pred)),len(set(gold))+len(set(pred)),
                    pred==gold, not pred, pred!=full,len(used),
                    *(sum(c[k] for c in used) for k in ('input_tokens','output_tokens','seconds'))])
        arrays[name] = np.array(list(values.values()),dtype=float)
        for m in orders:
            exits.append(dict(dataset=name,method=m,**{'stage_'+str(i):counts[m,i] for i in (2,3,4,5,8)}))
    require(ids['dergipark_tr']==ids['dergipark_en'], 'Unpaired DergiPark')
    require(ids['interpress'][23][0]=='interpress:303595006','Unexpected long document')
    write('exits',exits)
    return arrays


def summarize(arrays,refs):
    pilot = {(r['dataset'],r['method']):r for r in read(PILOT/'comparison.csv')}
    rng = np.random.default_rng(42)
    results, contrasts, estimates, draws = [], [], [], []
    for name in (*NAMES,'mean'):
        if name!='mean':
            a = arrays[name]
            if name!='dergipark_en':
                weights = rng.multinomial(100,[.01]*100,size=10000)
            score = 100*a[:,:,0].sum(1)/a[:,:,1].sum(1)
            boot = 100*(weights@a[:,:,0].T)/(weights@a[:,:,1].T)
            estimates.append(score)
            draws.append(boot)
        else:
            a = np.concatenate(list(arrays.values()),axis=1)
            score,boot = np.mean(estimates,0),np.mean(draws,0)
        totals = a.sum(1)
        for j,m in enumerate(METHODS):
            old = pilot[name,m]
            _,_,exact,empty,changed,calls,tin,tout,secs = totals[j]
            if name!='mean':
                ref = refs[name,m]
                require(np.allclose([score[j]/100,exact,empty,calls,secs],
                        [float(ref[k]) for k in ('micro_f1','exact','abstained','calls','seconds')]),
                        'Replay mismatch '+name+m)
                macro = float(ref['macro_f1'])*100
            else:
                macro = np.mean([float(refs[n,m]['macro_f1'])*100 for n in NAMES])
            saved = 100*(1-secs/totals[0,-1])
            results.append(dict(dataset=name,method=m,micro_pct=round(score[j],4),macro_pct=round(macro,4),
                pilot_pct=old['micro_pct'],shift_pp=round(score[j]-float(old['micro_pct']),4),
                delta_pp=round(score[j]-score[0],4),pilot_delta_pp=old['delta_pp'],
                exact=int(exact),abstain=int(empty),changed=int(changed),calls=int(calls),
                input_tokens=int(tin),output_tokens=int(tout),minutes=round(secs/60,3),
                saved_pct=round(saved,3),pilot_saved_pct=old['saved_pct']))
            for k in range(j):
                low,high = np.percentile(boot[:,j]-boot[:,k],[2.5,97.5])
                hit,base = a[j,:,2],a[k,:,2]
                contrasts.append(dict(dataset=name,method=m,reference=METHODS[k],
                    delta_pp=round(score[j]-score[k],4),lo=round(low,3),hi=round(high,3),
                    gains=int(sum(hit>base)),losses=int(sum(hit<base)),
                    minutes_saved=round((totals[k,-1]-secs)/60,3)))
    write('comparison',results)
    write('contrasts',contrasts)


def sensitivity(arrays):
    # Exclude the single extended-context case only in this secondary calculation.
    rng = np.random.default_rng(42)
    w = rng.multinomial(100,[.01]*100,size=10000)
    def ratios(a):
        return 100*(w@a[:,:,0].T)/(w@a[:,:,1].T)
    diff = ratios(arrays['dergipark_tr'])-ratios(arrays['dergipark_en'])
    scores, times = [], []
    for name,a in arrays.items():
        if name=='interpress':
            a = np.delete(a,23,axis=1)
        scores.append(100*a[:,:,0].sum(1)/a[:,:,1].sum(1))
        times.append(a[:,:,-1].sum(1))
    seconds = np.sum(times,0)
    mean = np.mean(scores,0)
    rows = []
    for j,m in enumerate(METHODS):
        lo,hi = np.percentile(diff[:,j],[2.5,97.5])
        rows.append(dict(method=m,without_long_micro=round(mean[j],4),
            without_long_delta_pp=round(mean[j]-mean[0],4),
            without_long_saved_pct=round(100*(1-seconds[j]/seconds[0]),3),
            tr_minus_en_pp=round(scores[-2][j]-scores[-1][j],4),
            paired_lo=round(lo,3),paired_hi=round(hi,3)))
    write('sensitivity',rows)


def main():
    ss = json.loads((PILOT/'ss_plan.json').read_text())
    plans = {k:json.loads((PILOT/f'frozen_{k}.json').read_text()) for k in ('212','214')}
    require(plans['212']['order']==plans['214']['order'], 'Distinct tuned orders')
    with TemporaryDirectory() as folder, ZipFile(ARCHIVE) as z:
        tmp = Path(folder)
        refs = controls(ss,plans,tmp)
        arrays = collect(z,tmp,ss,plans)
        summarize(arrays,refs)
        sensitivity(arrays)


if __name__=='__main__':
    main()
