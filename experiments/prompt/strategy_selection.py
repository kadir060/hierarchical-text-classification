"""Fit per-dataset HiEPS-SS on pilot archives or apply the saved pilot choices."""
import hashlib
import json
from functools import cache
from pathlib import Path

from htc.datasets import require
from htc.methods.hieps_ss import AMAZON, FULL, keys, select
from experiments.prompt.compare import NAMES

COHORTS = Path(__file__).with_name('cohorts.json')


def candidates(name):
    return (FULL,AMAZON) if name=='amazon' else (FULL,)


def protocol(meta):
    return dict(version=1,rule='static-pvv-drop-lt-1pp',strategies=list(keys(FULL)),
                cohorts=hashlib.sha256(COHORTS.read_bytes()).hexdigest(),
                **{k:meta[k] for k in ('model','revision','temperature','seed','context','max_new','arm')})


class Study:
    def __init__(self,meta,plan=None):
        self.split = meta['split']
        self.fit = self.split=='pilot_100'
        self.cohorts = json.loads(COHORTS.read_text())
        if self.fit:
            require(plan is None,'No frozen selection on a pilot')
            self.plan = dict(protocol=protocol(meta),source=meta['tag'],masks={})
        else:
            require(self.split=='holdout_100' and plan is not None,'Expected frozen pilot selection')
            require(plan['protocol']==protocol(meta) and
                    plan['source'].endswith('-pilot_100-'+meta['arm']),'Pilot protocol mismatch')
            require(set(plan['masks'])==set(NAMES),'Incomplete selection')
            for name in NAMES:
                masks = plan['masks'][name]
                require(set(masks)==set(map(str,candidates(name))),'Wrong candidate sets')
                for initial in candidates(name):
                    mask = masks[str(initial)]
                    keys(mask)
                    require(mask & initial==mask,'Strategy outside initial set')
            self.plan = plan

    def evaluate(self,name,docs,evaluate_mask,resources,reports):
        require([d.features.id for d in docs]==self.cohorts[name][self.split],'Cohort mismatch')
        require(set(self.cohorts[name]['pilot_100']).isdisjoint(self.cohorts[name]['holdout_100']),
                'Development and evaluation overlap')
        evaluate = cache(evaluate_mask)
        for initial in candidates(name):
            context = dict(dataset=name,arm=self.plan['protocol']['arm'],initial_mask=initial)
            if self.fit:
                mask,ranking,steps = select(lambda m:evaluate(m)['micro_f1'],initial)
                self.plan['masks'].setdefault(name,{})[str(initial)] = mask
                for key,rows in [('ss_ranking',ranking),('ss_steps',steps)]:
                    reports.setdefault(key,[]).extend(dict(**context,**r) for r in rows)
            else:
                mask = self.plan['masks'][name][str(initial)]
            base = evaluate(initial)
            for method,m in [('full',initial),('HiEPS-SS',mask)]:
                row = evaluate(m)
                use = {k:sum(resources[s][k] for s in keys(m)) for k in ('input_tokens','output_tokens')}
                reports.setdefault('ss_summary',[]).append(dict(**context,split=self.split,
                    method=method,**row,**use,drop_pp=100*(base['micro_f1']-row['micro_f1']),
                    saved_pct=100*(1-row['seconds']/base['seconds']) if base['seconds'] else ''))
