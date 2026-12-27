"""Inference shared by the CUDA server and the private Colab session."""
import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.prompt.compare import NAMES, compare_document
from experiments.prompt.policies import ORDER, STAGES, route
from htc.datasets import Input
from htc.methods.hieps import HiEPS, STRATEGIES, vote
from htc.methods.hieps_ss import HiEPSSS, keys, subset_vote

PILOT = Path(__file__).resolve().parents[2]/'experiments/pilot'
TUNED = tuple(json.loads((PILOT/'frozen_212.json').read_text())['order'])
SS = json.loads((PILOT/'ss_plan.json').read_text())['masks']
ORDERS = {'AP': ORDER, 'AP tuned': TUNED}
POLICIES = ('AP tuned','AP','Full','SS','212','214','all')


def masks(name):
    return {'Full':255, 'SS':SS[name]['255'], '212':212, '214':214}


def present(tree, row, choices, gold=None):
    def labels(path):
        return [tree.nodes[k].name for k in path]
    methods = {}
    for key,(pred,used) in choices.items():
        methods[key] = dict(path=labels(pred), ids=list(pred), used=list(used))
        if gold is not None:
            methods[key]['exact'] = list(pred)==gold
    return dict(methods=methods,proposals={k:[labels(p) for p in v['output']['paths']]
                for k,v in row['strategies'].items()})


def evaluate(name,tree,row,gold=None):
    choices = {k:(subset_vote(row['strategies'],tree,m)[1],keys(m)) for k,m in masks(name).items()}
    for k,order in ORDERS.items():
        choices[k] = route(row,'Progressive',order)
    return present(tree,row,choices,gold)


class Progressive:
    """Execute singles incrementally, caching their outputs for PVV fallback."""
    def __init__(self,model,order):
        self.model,self.order = model,order

    def predict(self,item,backend):
        results,counts = {},Counter()
        def run(key):
            ask = backend(item.id,key,item.text)
            output,layers = self.model.engine.run(key,ask,item.language)
            results[key] = dict(output=output,layers=layers)
            return output['paths']
        for n,key in enumerate(self.order,1):
            paths = run(key)
            if len(paths)==1 and paths[0]:
                counts[tuple(paths[0])] += 1
            if n in STAGES['Progressive'] and counts:
                path,freq = counts.most_common(1)[0]
                if 2*freq>n:
                    return dict(strategies=results,path_valid=path)
        for key in STRATEGIES:
            if key not in results:
                run(key)
        return dict(strategies=results,path_valid=vote(results,self.model.tree)[1])


def infer(name,tree,text,policy,gpu):
    if name not in NAMES or policy not in POLICIES or not isinstance(text,str) or not 20<=len(text.strip())<=40000:
        raise ValueError('Choose a supported dataset and policy and enter 20–40,000 characters.')
    doc = Input('manual',text.strip(),'tr' if name in ('interpress','dergipark_tr') else 'en')
    model = HiEPS(tree,'wos_codes' if name=='wos' else name)
    if policy in ORDERS:
        model = Progressive(model,ORDERS[policy])
    elif policy!='all':
        model = HiEPSSS(model,masks(name)[policy])
    start = time.perf_counter()
    with TemporaryDirectory() as tmp:
        pairs,_ = compare_document(model,doc,Path(tmp),gpu,'V4',('V4',))
    row = pairs['V4']
    used = list(row['strategies'])
    if policy=='all':
        result = evaluate(name,tree,row)
    else:
        result = present(tree,row,{policy:(row['path_valid'],used)})
    result['execution'] = dict(policy=policy,executed=used,early=policy in ORDERS and len(used)<8,
                              wall_seconds=round(time.perf_counter()-start,3),**row['cost'])
    return result
