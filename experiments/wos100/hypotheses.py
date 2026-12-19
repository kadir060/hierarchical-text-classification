"""WOS pilot replay. Run from the project root. No model calls."""
import json
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from sweep import KEYS, COSTS, check, load, metrics, votes, write

ORDER = ('path_single', 'dfs_single', 'flatten_single', 'bfs_single', 'parent_single')
POLICIES = ('A2', 'A3', 'Progressive')
ONES = {k: (1, 1) for k in KEYS}


def folds(n):
    indices = list(range(n))
    random.Random(42).shuffle(indices)
    for f in range(5):
        test = indices[f::5]
        yield sorted(set(indices)-set(test)), test


def fit(train, gold, saved):
    glob, level = {}, {}
    for k in KEYS:
        counts = []
        for l in range(2):
            sets = [set(saved[i,k][l])-{-1} for i in train]
            hits = sum(gold[i][l] in s for i,s in zip(train, sets))
            counts.append((2*hits, len(train)+sum(map(len, sets))))
        level[k] = tuple(a/b for a,b in counts)
        glob[k] = (sum(a for a,b in counts)/sum(b for a,b in counts),)*2
    return glob, level


def weighted(i, keys, saved, parents, weights):
    layers = []
    for l in range(2):
        counts = Counter()
        for k in keys:
            for x in saved[i,k][l]:
                if x != -1 and weights[k][l] > 0:
                    counts[x] += weights[k][l]
        layers.append(counts or Counter({-1:1}))
    a,b = layers
    options = ((x,y) for x in a if x != -1 for y in b if y == -1 or parents.get(y)==x)
    def score(pair):
        x,y = pair
        p = b[y]/b.total() if y != -1 else .01
        return (a[x]/a.total())*p*p
    return max(options, key=score, default=(-1,-1))


def route(i, policy, saved, parents, order=ORDER):
    stages = {'A2':[2], 'A3':[3], 'Progressive':[2,3,4,5]}[policy]
    counts = Counter()
    for n,k in enumerate(order,1):
        x,y = (v[0] for v in saved[i,k])
        if parents.get(y)==x:
            counts[x,y] += 1
        if n in stages and counts:
            pair, freq = counts.most_common(1)[0]
            if freq == n or (policy=='Progressive' and freq*2 > n):
                return order[:n], pair
        if n == stages[-1]:
            break
    return KEYS, None


def interval(paths, baseline, gold):
    # Paired bootstrap conditional on the fitted out-of-fold predictions.
    def stats(p):
        return [(2*len((set(pair)-{-1}) & set(t)), 2+len(set(pair)-{-1}))
                for pair,t in zip(p,gold)]
    rows = [(*a,*b) for a,b in zip(stats(paths),stats(baseline))]
    rng = random.Random(42)
    diffs = []
    for _ in range(10000):
        a,b,c,d = map(sum,zip(*rng.choices(rows,k=len(rows))))
        diffs.append(a/b-c/d)
    diffs.sort()
    return diffs[249],diffs[9749]


def run():
    root = Path('results/wos100_hypotheses')
    root.mkdir(exist_ok=True)
    with ZipFile('results/wos100_qwen14b_results.zip') as z:
        ids,gold,parents,saved,totals = load(z,Path('data/processed/wos'))
        lengths = [len(json.loads(r)['text'].split()) for r in z.read('documents.jsonl').splitlines()]
        cost = {}
        for i in range(len(ids)):
            for k in KEYS:
                calls = json.loads(z.read(f'{i:03}_{k}.json'))['calls']
                cost[i,k] = dict(calls=len(calls), **{x:sum(c[x] for c in calls) for x in COSTS[1:]})
    n = len(ids)
    all_i = range(n)
    splits = list(folds(n))
    fold = {i:f for f,(_,test) in enumerate(splits) for i in test}
    subsets = {m:tuple(k for j,k in enumerate(KEYS) if m & (1<<j)) for m in range(1,256)}
    cache = {}
    for m,keys in subsets.items():
        cache[m] = []
        for i in all_i:
            pooled = [[x for k in keys for x in saved[i,k][l]] for l in range(2)]
            path = votes(pooled,parents)[1]
            check(weighted(i,keys,saved,parents,ONES)==path,'Equal weight mismatch')
            cache[m].append(path)
    base = cache[255]
    check(all(tuple(v[0] for v in saved[i,'path_valid'])==base[i] for i in all_i),'Baseline')
    summary,details,weights_log = [],[],[]
    def evaluate(name, decisions):
        pred = [p for keys,p in decisions]
        early = [i for i,(keys,p) in enumerate(decisions) if len(keys)<8 and name.startswith(('A','Progressive'))]
        costs = {x:sum(cost[i,k][x] for i,(ks,_) in enumerate(decisions) for k in ks) for x in COSTS}
        low,high = interval(pred,base,gold)
        summary.append(dict(method=name,**metrics(pred,gold,parents),**costs,
            time_saved=1-costs['seconds']/summary[0]['seconds'] if summary else 0,
            avg_strategies=sum(len(ks) for ks,p in decisions)/n,avg_calls=costs['calls']/n,
            avg_seconds=costs['seconds']/n,early=len(early),
            early_exact=sum(pred[i]==gold[i] for i in early)/len(early) if early else '',
            delta_low=low,delta_high=high))
        for i,(keys,p) in enumerate(decisions):
            details.append(dict(method=name,id=ids[i],fold=fold[i],words=lengths[i],
                strategies='+'.join(keys),early=int(i in early),gold1=gold[i][0],gold2=gold[i][1],
                pred1=p[0],pred2=p[1],**{x:sum(cost[i,k][x] for k in keys) for x in COSTS}))
    evaluate('Original',[(KEYS,p) for p in base])
    routes = {a:[route(i,a,saved,parents) for i in all_i] for a in POLICIES}
    for a in POLICIES:
        evaluate(a,[(ks,p or base[i]) for i,(ks,p) in enumerate(routes[a])])
    fitted = []
    for f,(train,test) in enumerate(splits):
        g,l = fit(train,gold,saved)
        fitted.append((g,l))
        for k in KEYS:
            weights_log.append(dict(fold=f,strategy=k,global_f1=g[k][0],l1_f1=l[k][0],l2_f1=l[k][1]))
    for j,name in enumerate(('Global','Level')):
        paths = [weighted(i,KEYS,saved,parents,fitted[fold[i]][j]) for i in all_i]
        evaluate(name,[(KEYS,p) for p in paths])
        if name=='Level':
            for a in POLICIES:
                evaluate(a+'+Level',[(ks,p or paths[i]) for i,(ks,p) in enumerate(routes[a])])
    chosen = []
    for f,(train,test) in enumerate(splits):
        def micro(m):
            return metrics([cache[m][i] for i in train],[gold[i] for i in train],parents)['micro']
        cutoff = micro(255)-.01
        chosen.append(min((m for m in subsets if micro(m)>=cutoff),
                          key=lambda m:sum(cost[i,k]['seconds'] for i in train for k in subsets[m])))
    print('Static masks',chosen)
    evaluate('Static-CV',[(subsets[chosen[fold[i]]],cache[chosen[fold[i]]][i]) for i in all_i])
    write(root/'summary.csv',summary)
    write(root/'decisions.csv',details)
    write(root/'weights.csv',weights_log)
    for r in summary:
        print(r['method'],*(round(r[x],4) if r[x]!='' else '-' for x in
              ('micro','macro','exact','valid','seconds','time_saved','calls','early','early_exact','delta_low','delta_high')))


if __name__ == '__main__':
    run()
