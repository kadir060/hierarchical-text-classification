"""Eight-strategy HiEPS classifier. Only features and taxonomy enter inference."""
from collections import Counter
from math import prod

from .generic import Generic
from .wos import WOS

STRATEGIES = ('path_single','path_all','bfs_single','dfs_single',
              'flatten_single','flatten_all','parent_single','parent_all')


def vote(results, tree, wos=False):
    counts = [Counter(x for k in STRATEGIES for x in results[k]['layers'][l] if x!=-1)
              for l in range(tree.get_max_depth())]
    majority = tuple(max(c,key=c.get) if c else -1 for c in counts)
    if wos:
        a,b = counts
        options = ((x,y) for x in a for y in (b or [-1])
                   if y==-1 or x in tree.get_parents(y))
        def score(path):
            x,y = path
            p = b[y]/b.total() if y!=-1 else .01
            return (a[x]/a.total())*p*p
        return majority,max(options,key=score,default=(-1,-1))

    # Keep a separate stop vote for each short path, so a single
    # ancestor-only prediction cannot absorb all its descendants' votes.
    depth = len(counts)
    for k in STRATEGIES:
        for path in results[k]['output']['paths']:
            for l in range(len(path),depth):
                counts[l][tuple(path)] += 1
    def candidates(prefix=()):
        if len(prefix)==depth:
            yield prefix
            return
        layer = counts[len(prefix)]
        if prefix in layer:
            yield prefix
        for x in layer:
            if isinstance(x,int) and (not prefix or prefix[-1] in tree.get_parents(x)):
                yield from candidates(prefix+(x,))

    def score(path):
        return prod((layer[path[l] if l<len(path) else path]/layer.total())**(l+1)
                    for l,layer in enumerate(counts))
    return majority,max(candidates(),key=score,default=())


class HiEPS:
    def __init__(self, taxonomy, dataset, mixed=None):
        self.tree = taxonomy
        self.wos = dataset=='wos'
        if mixed is None:
            mixed = dataset.startswith('dergipark_') or dataset in ('rcv1','toy')
        self.engine = WOS(taxonomy) if self.wos else Generic(taxonomy,mixed)

    def predict(self,item,backend):
        text = item.text.replace('\n',' ') if self.wos else item.text
        results = {}
        for key in STRATEGIES:
            ask = backend(item.id,key,text)
            if self.wos:
                output,layers = self.engine.run(key,ask)
            else:
                output,layers = self.engine.run(key,ask,item.language)
            results[key] = dict(output=output,layers=layers)
        majority,path = vote(results,self.tree,self.wos)
        return dict(document_id=item.id,strategies=results,majority=majority,path_valid=path,
                    predicted_paths=[path] if self.tree.is_valid_path(path) else [])
