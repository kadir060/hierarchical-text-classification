"""Pilot-compatible WOS prompts and matching conventions (HiEPS 41bf4bd)."""
import json
from . import templates as t


def normalize(raw):
    return raw.removesuffix('.').removesuffix(',').replace('\n', ' ').strip().lower()


def match(raw, choices):
    counts = [raw.lower().count(name.lower()) for name in choices]
    if not any(counts):
        return 'none_class'
    best = counts.index(max(counts))
    ties = [i for i, count in enumerate(counts) if count == counts[best]]
    if len(ties) > 1:
        if len(ties) > 2:
            import numpy as np
            ties = np.argsort(counts)[-2:]
        a,b = (choices[i] for i in ties)
        if a in b or b in a:
            return max((a,b), key=len).lower()
    return choices[best].lower()


def clean(values):
    valid = set(values)
    valid.discard(-1)
    return list(valid) or [-1]


class WOS:
    def __init__(self, tree):
        self.tree = tree
        self.names = {i:n.name for i,n in tree.nodes.items()}
        self.ids = {v.lower():k for k,v in self.names.items()}
        self.roots = tree.get_roots()
        self.leaves = tree.get_labels_by_level(2)
        self.levels = [self.labels(self.roots), self.labels(self.leaves)]
        # The reference DFS pickle has a distinct order from BFS.
        mapping = {self.names[i]:self.labels(tree.get_children(i)) for i in (3,1,4,2,5,0,6)}
        self.dfs = t.DFS.format(json.dumps(mapping, indent=2))
        children = [(self.names[i], ', '.join(self.labels(tree.get_children(i)))) for i in self.roots]
        self.bfs = t.BFS.format('['+', '.join(self.levels[0])+']',
                                ''.join(f'\n  [{c}] (subdomains of {p}); ' for p,c in children))
        self.fine = t.FINE.format('; '.join(f'{p}: ({c})' for p,c in children))

    def labels(self, ids):
        return [self.names[i] for i in ids]

    def parent(self, i):
        return self.tree.get_parents(i)[0] if i != -1 else -1

    def path(self, i):
        return self.names[self.parent(i)] + ', ' + self.names[i]

    def generate(self, method, mode, ask):
        def call(prompt):
            return normalize(ask(prompt))
        if method == 'dfs':
            return call(self.dfs)
        if method == 'bfs':
            return call(self.bfs)
        if method == 'flatten':
            return call(t.TELE[mode].format(', '.join(self.levels[1])))
        if method == 'path':
            return call(t.PATH[mode].format('; '.join(map(self.path,self.leaves))))
        raw = call(t.TELE[mode].format(', '.join(self.levels[0])) + self.fine)
        if mode == 'single':
            name = match(raw,self.levels[0])
            if name not in self.ids:
                return 'none_class, none_class'
            options = self.labels(self.tree.get_children(self.ids[name]))
            second = call(t.TELE[mode].format(', '.join(options)) + t.COARSE.format(name))
            return name + ', ' + match(second,options)

        def select(response, choices):
            return clean(self.ids.get(match(s,choices).split(', ')[-1],-1)
                         for s in response.split('||'))
        roots = select(raw,self.levels[0])
        if roots == [-1]:
            return 'none_class, none_class'
        paths = [self.path(c) for p in roots for c in self.tree.get_children(p)]
        children = select(call(t.PATH[mode].format('; '.join(paths))),paths)
        return '||'.join(self.labels(roots)) + ', ' + (
            'none_class' if children == [-1] else '||'.join(self.labels(children)))

    def run(self, key, ask):
        method, mode = key.split('_')
        out = self.generate(method,mode,ask)
        def parse(value, level):
            def lookup(s):
                return self.ids.get(match(s,self.levels[level]),-1)
            if mode == 'single':
                return [lookup(value)]
            return clean(lookup(normalize(s)) for s in value.split('||'))
        if method == 'flatten':
            children = parse(out,1)
            layers = [clean(map(self.parent,children)), children]
        else:
            parts = out.replace('||',', ').split(', ') if method in ('dfs','bfs') else out.split(', ')
            split = len(parts)==2 and (mode=='single' or method=='parent')
            layers = [parse(parts[l] if split else out,l) for l in range(2)]
        return out,layers
