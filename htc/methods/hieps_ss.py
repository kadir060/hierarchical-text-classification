"""HiEPS strategy selection (Appendix A), fitted on labelled development data."""
from decimal import Decimal
from functools import cache

from .hieps import STRATEGIES, vote

FULL = (1 << len(STRATEGIES)) - 1
AMAZON = sum(1 << i for i,k in enumerate(STRATEGIES) if not k.startswith('flatten'))
TOLERANCE = Decimal('0.01')


def keys(mask):
    if type(mask) is not int or not 1 <= mask <= FULL:
        raise ValueError('Expected a nonempty HiEPS mask')
    return tuple(k for i,k in enumerate(STRATEGIES) if mask & (1 << i))


def select(score, initial=FULL, *, tie_costs=None):
    """score(mask) returns PVV micro-F1 on the same development examples."""
    candidates = keys(initial)

    @cache
    def evaluate(mask):
        value = Decimal(str(score(mask)))
        if not value.is_finite() or not 0 <= value <= 1:
            raise ValueError('Invalid Micro-F1')
        return value

    baseline = evaluate(initial)
    if len(candidates)==1:
        return initial,[],[]
    bits = {key:1 << STRATEGIES.index(key) for key in candidates}
    # Rank once against the full set. Stable sort resolves ties in canonical order.
    losses = {k:baseline-evaluate(initial ^ bits[k]) for k in candidates}
    def priority(key):
        return losses[key], -tie_costs[key] if tie_costs is not None else 0
    order = sorted(candidates,key=priority)
    ranking = [dict(rank=i,strategy=k,contribution_pp=float(100*losses[k]))
               for i,k in enumerate(order,1)]
    mask = initial
    trace = []
    for key in order[:-1]:
        proposed = mask ^ bits[key]
        value = evaluate(proposed)
        drop = baseline-value
        accepted = drop < TOLERANCE
        trace.append(dict(remove=key,trial_mask=proposed,micro_f1=float(value),
                          drop_pp=float(100*drop),accepted=accepted))
        if not accepted:
            break
        mask = proposed
    return mask,ranking,trace


def subset_vote(results,tree,mask,wos=False):
    active = keys(mask)
    empty = dict(layers=[[] for _ in range(tree.get_max_depth())],output=dict(paths=[]))
    return vote({k:results[k] if k in active else empty for k in STRATEGIES},tree,wos)


class HiEPSSS:
    """Apply one frozen mask. Only retained strategies call the backend."""
    def __init__(self,model,mask):
        self.model = model
        self.mask = mask
        self.strategies = keys(mask)

    def predict(self,item,backend):
        model = self.model
        text = item.text.replace('\n',' ') if model.wos else item.text
        results = {}
        for key in self.strategies:
            ask = backend(item.id,key,text)
            args = () if model.wos else (item.language,)
            output,layers = model.engine.run(key,ask,*args)
            results[key] = dict(output=output,layers=layers)
        majority,path = subset_vote(results,model.tree,self.mask,model.wos)
        return dict(document_id=item.id,strategies=results,majority=majority,path_valid=path,
                    predicted_paths=[path] if model.tree.is_valid_path(path) else [])
