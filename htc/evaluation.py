"""Shared label-set scores for hierarchical predictions, including abstentions."""
from collections import Counter


def scores(pairs, taxonomy):
    """Pairs of (gold paths, predicted paths) in matching document order."""
    tp, actual, predicted = Counter(), Counter(), Counter()
    examples = exact = empty = valid = count = 0
    for gold, pred in pairs:
        truth = set(map(tuple, gold))
        guesses = set(map(tuple, pred))
        if not truth or not all(taxonomy.is_valid_path(p) for p in truth):
            raise ValueError('Missing or invalid ground truth')
        a = {x for path in truth for x in path}
        b = {x for path in guesses for x in path if x != -1}
        actual.update(a)
        predicted.update(b)
        tp.update(a & b)
        examples += 2*len(a & b)/(len(a)+len(b))
        exact += truth == guesses
        empty += not b
        valid += bool(b) and all(taxonomy.is_valid_path(p) for p in guesses)
        count += 1
    if not count:
        raise ValueError('Empty evaluation')
    return dict(documents=count, micro_f1=2*tp.total()/(actual.total()+predicted.total()),
                macro_f1=sum(2*v/(actual[k]+predicted[k]) for k,v in tp.items())/len(taxonomy.nodes),
                example_f1=examples/count, precision=tp.total()/(predicted.total() or 1),
                recall=tp.total()/actual.total(),exact=exact,valid=valid,abstained=empty)
