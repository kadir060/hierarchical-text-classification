"""ID-based strategies for multilingual trees and DAGs."""
from collections import defaultdict
import re


class ContextOverflow(Exception):
    """The remote tokenizer rejected a menu that passed the local estimate."""


class Generic:
    def __init__(self, tree, mixed):
        self.tree = tree
        self.mixed = mixed
        self.endpoints = set(tree.nodes if mixed else tree.get_leaves())
        self.paths = [p for k in tree.nodes for p in tree.get_paths(k)]
        self.codes = {p:f'P{i}' for i,p in enumerate(self.paths)}
        self.ends = [p for p in self.paths if p[-1] in self.endpoints]
        self.by_node = defaultdict(list)
        for p in self.ends:
            self.by_node[p[-1]].append(p)

    def name(self,k):
        return self.tree.nodes[k].name.replace('\n',' ')

    def run(self,key,ask,language):
        tr = language == 'tr'
        method,mode = key.split('_')
        multi = mode == 'all'
        raw = []

        def select(options):
            if not options:
                return []
            if tr:
                task = ('İlgili tüm kodları || ile ayırarak yaz.' if multi else
                        'En uygun tek kodu yaz.')
                task += ' Yalnızca listedeki kodları kullan. Eşleşme yoksa NONE yaz.\n'
            else:
                task = ('Return all relevant codes separated by ||.' if multi else
                        'Return the single most suitable code.')
                task += ' Use only listed codes. Return NONE for no match.\n'
            def query(items):
                if method in ('bfs','dfs'):
                    # Rebuild the induced tree for this chunk. An unmarked ancestor
                    # provides context but is not itself an answer option.
                    options_by_path = {p:code for code,_,p in items}
                    prefixes = {p[:i] for p in options_by_path for i in range(1,len(p)+1)}
                    lines = []
                    for p in sorted(prefixes,key=traversal):
                        code = options_by_path.get(p,'-')
                        if method=='dfs':
                            lines.append('  '*(len(p)-1)+code+' '+self.name(p[-1]))
                        else:
                            lines.append(f'L{len(p)} '+code+' '+' > '.join(map(self.name,p)))
                    prompt = task + '\n'.join(lines)
                else:
                    prompt = task + '\n'.join(code+' '+desc for code,desc,_ in items)
                fits = getattr(ask,'fits',None)
                try:
                    if fits and not fits(prompt):
                        raise ContextOverflow
                    reply = ask(prompt)
                except ContextOverflow:
                    if len(items)<2:
                        raise ValueError('Document and one option exceed context budget')
                    mid = len(items)//2
                    winners = query(items[:mid])+query(items[mid:])
                    if multi or len(winners)<2:
                        return winners
                    if len(items)==2:
                        raise ValueError('Insufficient context for two finalists')
                    return query(winners)
                raw.append(reply)
                choices = {item[0]:item for item in items}
                codes = dict.fromkeys(re.findall(r'\b[PN]\d+\b',reply.upper()))
                selected = [choices[c] for c in codes if c in choices]
                return selected if multi else selected[:1]
            return [v for _,_,v in query(options)]

        def path_option(p,desc=None):
            return self.codes[p],desc or ' > '.join(map(self.name,p)),p

        if method=='flatten':
            chosen = select([(f'N{k}',self.name(k),k) for k in self.by_node])
            paths = [p for k in chosen for p in self.by_node[k]]
        elif method=='parent':
            paths = []
            frontier = [()]
            while frontier:
                options = []
                for p in frontier:
                    kids = self.tree.get_children(p[-1]) if p else self.tree.get_roots()
                    if p and self.mixed:
                        options.append(path_option(p,('Bitir: ' if tr else 'Stop: ')+
                                                   ' > '.join(map(self.name,p))))
                    for k in kids:
                        q = p+(k,)
                        desc = ' > '.join(map(self.name,q))
                        below = self.tree.get_children(k)
                        if below:
                            desc += ' ('+', '.join(map(self.name,below))+')'
                        options.append(path_option(q,desc))
                chosen = select(options)
                previous = set(frontier)
                frontier = []
                for p in chosen:
                    if p in previous or not self.tree.get_children(p[-1]):
                        paths.append(p)
                    else:
                        frontier.append(p)
        else:
            paths_order = self.ends
            if method in ('bfs','dfs'):
                # Encode ancestry explicitly so each context chunk is self-contained.
                rank = {k:i for i,k in enumerate(self.tree.to_dfs())}
                def traversal(p):
                    return ((len(p),) if method=='bfs' else ()) + tuple(rank[k] for k in p)
                paths_order = sorted(self.ends,key=traversal)
            paths = select([path_option(p) for p in paths_order])
        layers = [list(dict.fromkeys(p[l] for p in paths if l<len(p))) or [-1]
                  for l in range(self.tree.get_max_depth())]
        return dict(responses=raw,paths=paths),layers
