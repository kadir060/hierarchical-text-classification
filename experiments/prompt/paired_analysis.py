"""Paired exploratory intervals with resampling by source article within datasets."""
import csv
import random
from collections import defaultdict
from pathlib import Path

from experiments.prompt.analyze import write


def bootstrap(rows, repeats=10000):
    # Aligned DergiPark doc indices are verified in the upstream smoke audit.
    blocks = defaultdict(lambda:defaultdict(list))
    for row in rows:
        source = row['dataset'].split('_')[0]
        blocks[source][row['doc']].append(row)
    rng = random.Random(42)
    specs = [('hit',1),('top1',1),('correct_none',0),('strict_success',None)]
    output = []
    for metric,positive in specs:
        strata = []
        for docs in blocks.values():
            strata.append([(sum(int(r['V4_'+metric])-int(r['V3_'+metric]) for r in rs),
                           sum(positive is None or int(r['positive'])==positive for r in rs))
                           for rs in docs.values()])
        def diff(pairs):
            delta,n = map(sum,zip(*pairs))
            return delta/n
        values = sorted(diff([x for group in strata for x in rng.choices(group,k=len(group))])
                        for _ in range(repeats))
        output.append(dict(metric=metric,delta=diff(sum(strata,[])),low=values[repeats//40-1],
                           high=values[repeats-repeats//40-1]))
    return output


if __name__=='__main__':
    out = Path(__file__).parent/'analysis'
    with (out/'paired.csv').open() as f:
        write(out/'intervals.csv',bootstrap(list(csv.DictReader(f))))
