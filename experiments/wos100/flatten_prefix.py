"""Paired prefix replay on the original WOS100 name-based predictions."""
import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.wos100.sweep import KEYS, check, load, metrics, votes, write
from htc.datasets import load_dataset
from htc.methods.hieps.wos import WOS

KEY = 'flatten_all'
RULES = ('majority','path_valid')
CAPS = (None,3,5,10,20,0)


def prefix(raw,k):
    """Count nonempty raw fields before label matching. Charge the closing separator."""
    if k is None:
        return raw,raw
    if k==0:
        return '',''
    check(k>0,'Negative cap')
    fields = raw.split('||')
    indices = [i for i,s in enumerate(fields) if s.strip()]
    if len(indices)<=k:
        return raw,raw
    result = '||'.join(fields[:indices[k-1]+1])
    return result,result+'||'


def decide(saved,i,layers,parents):
    selected = [layers if k==KEY else saved[i,k] for k in KEYS if k!=KEY or layers is not None]
    return votes([[v for row in selected for v in row[level]] for level in (0,1)],parents)


def run(tokenizer_path,out):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    def tokens(text):
        return len(tok.encode(text,add_special_tokens=False).ids)
    folder = Path('data/processed/wos')
    engine = WOS(load_dataset(folder).taxonomy)
    with ZipFile('results/wos100_qwen14b_results.zip') as z:
        ids,gold,parents,saved,costs = load(z,folder)
        def calls(k):
            return [json.loads(z.read(f'{i:03}_{k}.json'))['calls'][0] for i in range(len(ids))]
        flat = calls(KEY)
        fit = calls('flatten_single')+flat
    # Estimate prefill and short response costs from the same 134-label menus.
    X = [[1,c['input_tokens'],c['output_tokens']] for c in fit]
    y = np.array([c['seconds'] for c in fit])
    beta = np.linalg.lstsq(X,y,rcond=None)[0]
    errors = y-X@beta
    rest = sum((v for k,v in costs.items() if k!=KEY),Counter())
    full = rest['seconds']+costs[KEY]['seconds']
    leaves = {engine.names[k].lower():k for k in parents}
    diag,details,summary = [],[],[]
    for i,c in enumerate(flat):
        names = [s.strip().lower() for s in c['raw'].split('||') if s.strip()]
        invalid = [j for j,s in enumerate(names,1) if s not in leaves]
        target = engine.names[gold[i][1]].lower()
        diag.append(dict(index=i,fields=len(names),invalid=len(invalid),
                         first_invalid=invalid[0] if invalid else None,
                         duplicates=len(names)-len(set(names)),
                         gold_rank=names.index(target)+1 if target in names else None,
                         retokenized=tokens(c['raw']),
                         **{k:c[k] for k in ('seconds','input_tokens','output_tokens','limit')}))
    check(max(abs(d['retokenized']-d['output_tokens']) for d in diag)<=2,'Tokenizer mismatch')
    for k in CAPS:
        label = 'full' if k is None else str(k) if k else 'omit'
        predictions = [[],[]]
        totals = Counter()
        for i,c in enumerate(flat):
            raw,billed = prefix(c['raw'],k)
            cut = billed!=c['raw']
            n = min(tokens(billed),c['output_tokens']) if cut else c['output_tokens']
            secs = float(beta@[1,c['input_tokens'],n]) if cut else c['seconds']
            if k==0:
                layers,n,secs = None,0,0
            else:
                _,layers = engine.run(KEY,lambda prompt,text=raw:text)
            decisions = decide(saved,i,layers,parents)
            if k is None:
                check(tuple(map(tuple,layers))==saved[i,KEY],'Original parser mismatch')
                check(all(decisions[j]==tuple(x[0] for x in saved[i,r])
                          for j,r in enumerate(RULES)),'Original vote mismatch')
            for j,p in enumerate(decisions):
                predictions[j].append(p)
            rank = diag[i]['gold_rank']
            record = dict(flat_tokens=n,flat_seconds=secs,cut=int(cut and k!=0),
                          strict_hit=int(rank is not None and (k is None or rank<=k)),
                          parsed_hit=int(layers is not None and gold[i][1] in layers[1]),
                          parsed_leaves=sum(v!=-1 for v in layers[1]) if layers else 0)
            totals.update(record)
            details.append(dict(index=i,cap=label,**record,gold=gold[i][1],
                                mv_root=decisions[0][0],mv_leaf=decisions[0][1],
                                pvv_root=decisions[1][0],pvv_leaf=decisions[1][1]))
        if k is None:
            baseline = predictions
        seconds = rest['seconds']+totals['flat_seconds']
        for j,rule in enumerate(RULES):
            pred = predictions[j]
            wins = sum(p==g and b!=g for p,b,g in zip(pred,baseline[j],gold))
            losses = sum(p!=g and b==g for p,b,g in zip(pred,baseline[j],gold))
            summary.append(dict(cap=label,vote=rule,**metrics(pred,gold,parents),
                changed=sum(p!=b for p,b in zip(pred,baseline[j])),wins=wins,losses=losses,
                **totals,output_tokens=rest['output_tokens']+totals['flat_tokens'],
                calls=rest['calls']+(100 if k!=0 else 0),seconds=seconds,
                saving_pct=100*(1-seconds/full),estimated=int(bool(k))))
    stats = dict(tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                 coefficients=beta.tolist(),fit_mae_seconds=float(np.mean(abs(errors))),
                 fit_r2=float(1-errors@errors/np.sum((y-y.mean())**2)),
                 fields=sum(d['fields'] for d in diag),invalid=sum(d['invalid'] for d in diag),
                 duplicates=sum(d['duplicates'] for d in diag),
                 median_first_invalid=statistics.median(d['first_invalid'] for d in diag if d['first_invalid']),
                 seconds_at_limit=sum(c['seconds'] for c in flat if c['limit']))
    for key in ('input_tokens','output_tokens'):
        stats[key+'_time_r']=statistics.correlation([c[key] for c in flat],[c['seconds'] for c in flat])
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [('summary',summary),('decisions',details),('diagnostics',diag)]:
        path = out/(name+'.csv')
        write(path,rows)
        path.write_text(path.read_text())
    (out/'timing.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tokenizer',type=Path)
    parser.add_argument('--out',type=Path,default=Path('experiments/wos100/flatten'))
    args = parser.parse_args()
    run(args.tokenizer,args.out)
