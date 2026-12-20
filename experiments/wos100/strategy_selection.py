"""Original WOS name-based strategy selection and five-fold out-of-fold replay."""
import csv
import json
import random
from collections import Counter
from functools import cache
from pathlib import Path
from zipfile import ZipFile

from htc.methods.hieps_ss import FULL,keys,select
from experiments.wos100.sweep import KEYS,load,metrics,votes,check

HERE = Path(__file__).parent
OUT = HERE/'selection'


def main():
    with ZipFile('results/wos100_qwen14b_results.zip') as z:
        order,gold,parents,saved,_ = load(z,Path('data/processed/wos'))
        costs = {}
        for i in range(len(order)):
            for k in KEYS:
                calls = json.loads(z.read(f'{i:03}_{k}.json'))['calls']
                costs[i,k] = Counter(calls=len(calls),**{m:sum(c[m] for c in calls)
                    for m in ('seconds','input_tokens','output_tokens')})

    @cache
    def predict(i,mask):
        pooled = [[v for k in keys(mask) for v in saved[i,k][level]] for level in (0,1)]
        return votes(pooled,parents)[1]

    def evaluate(ids,masks):
        return metrics([predict(i,masks[i]) for i in ids],[gold[i] for i in ids],parents)

    def summarize(ids,masks):
        use = sum((costs[i,k] for i in ids for k in keys(masks[i])),Counter())
        base = sum(costs[i,k]['seconds'] for i in ids for k in KEYS)
        return dict(**evaluate(ids,masks),**use,saved_pct=100*(1-use['seconds']/base))

    ids = list(range(len(order)))
    full = dict.fromkeys(ids,FULL)
    check(all(predict(i,FULL)==tuple(v[0] for v in saved[i,'path_valid']) for i in ids),
          'Baseline mismatch')
    results = [dict(mode='full',mask=FULL,**summarize(ids,full))]
    ranking,steps,oof,folds = [],[],{},[]
    alt_oof, sensitivity = {},[]
    shuffled = ids.copy()
    random.Random(42).shuffle(shuffled)
    for f in range(6):
        test = shuffled[f-1::5] if f else ids
        train = sorted(set(ids)-set(test)) if f else ids
        def score(mask):
            return evaluate(train,dict.fromkeys(train,mask))['micro']
        mask,r,t = select(score)
        # Sensitivity analysis only. Never use test-fold timings to break ties.
        times = {k:sum(costs[i,k]['seconds'] for i in train) for k in KEYS}
        alt,_,_ = select(score,tie_costs=times)
        if f:
            alt_oof.update(dict.fromkeys(test,alt))
        sensitivity.append(dict(fold=f,mask=alt,train_micro=score(alt),
                                **summarize(test,dict.fromkeys(test,alt))))
        ranking.extend(dict(fold=f,**row) for row in r)
        steps.extend(dict(fold=f,**row) for row in t)
        if not f:
            results.append(dict(mode='development_fit',mask=mask,
                                **summarize(ids,dict.fromkeys(ids,mask))))
        else:
            check(not set(test).intersection(oof),'Overlapping test folds')
            oof.update(dict.fromkeys(test,mask))
            folds.append(dict(fold=f,mask=mask,train_micro=score(mask),
                              full_test_micro=evaluate(test,full)['micro'],**summarize(test,oof)))
    check(set(oof)==set(ids),'Missing test fold')
    results.append(dict(mode='out_of_fold',mask='varies',**summarize(ids,oof)))
    sensitivity.append(dict(fold='out_of_fold',mask='varies',train_micro='',
                            **summarize(ids,alt_oof)))
    OUT.mkdir(exist_ok=True)
    for name,rows in [('summary',results),('ranking',ranking),('steps',steps),('folds',folds),
                      ('cost_ties',sensitivity)]:
        with (OUT/(name+'.csv')).open('w',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
