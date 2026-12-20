"""Replay the original adaptive rules on generic paths, without using gold to route."""
from collections import Counter
from itertools import permutations

from htc.evaluation import scores
from htc.methods.hieps import STRATEGIES

ORDER = ('path_single','dfs_single','flatten_single','bfs_single','parent_single')
STAGES = {'A2':(2,), 'A3':(3,), 'Progressive':(2,3,4,5)}


def route(row,policy,order):
    counts = Counter()
    stages = STAGES[policy]
    for n,key in enumerate(order,1):
        proposals = row['strategies'][key]['output']['paths']
        # A flat leaf in a DAG can imply several paths. Do not break that tie here.
        if len(proposals)==1 and proposals[0]:
            counts[tuple(proposals[0])] += 1
        if n in stages and counts:
            path,freq = counts.most_common(1)[0]
            if freq==n or (policy=='Progressive' and 2*freq>n):
                return path,order[:n]
        if n==stages[-1]:
            break
    return row['path_valid'],STRATEGIES


def replay(docs,rows,tree,per_doc,search,configs=None):
    configs = configs or [(policy,ORDER) for policy in STAGES]
    if search:
        configs.extend(('Progressive',order) for order in permutations(ORDER) if order!=ORDER)
    for policy,order in configs:
        used = Counter()
        exits = Counter()
        pairs = []
        for d,row,resources in zip(docs,rows,per_doc,strict=True):
            path,keys = route(row,policy,order)
            exits[len(keys)] += 1
            pairs.append((d.paths,[path] if path else []))
            for key in keys:
                used.update(resources[key])
        yield dict(policy=policy,order=' '.join(order),original=int(order==ORDER),
                   **scores(pairs,tree),**{f'exit_{i}':exits[i] for i in (2,3,4,5,8)},**used)

def validate_plan(plan,arm):
    """One common operating point across the six corpora."""
    if plan.get('arm') != arm:
        raise ValueError('Frozen arm mismatch')
    mask = plan.get('mask')
    if type(mask) is not int or not 1 <= mask <= 255:
        raise ValueError('Invalid subset mask')
    order = tuple(plan.get('order',[]))
    if sorted(order)!=sorted(ORDER):
        raise ValueError('Expected each single strategy exactly once')
    return mask,order
