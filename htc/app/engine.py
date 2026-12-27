"""Load trained HGCLR runs and classify long text with them."""
import json
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

WINDOWS = 12          # longest text: about 12 x 254 tokens
CONTINUE = 0.5        # mixed-depth datasets stop above a child less likely than this
MIXED_DEPTH = ('dergipark',)


def best_path(probability, taxonomy, mixed):
    """Walk down the tree through the most likely child. Always a valid path."""
    path, options = [], taxonomy.get_roots()
    while options:
        choice = max(options, key=probability.__getitem__)
        if path and mixed and probability[choice] < CONTINUE:
            break
        path.append(choice)
        options = taxonomy.get_children(choice)
    return path


def windows(ids, size, limit=WINDOWS):
    return [ids[i:i + size] for i in range(0, len(ids), size)][:limit] or [[]]


def summarize(text, count=3):
    """Extractive summary: the sentences whose words are most frequent, in reading order."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?…])\s+(?=[^\W\d_a-zçğıöşü]|["“])|\n+', text) if s.strip()]
    sentences = list(dict.fromkeys(sentences))
    if len(sentences) <= count:
        return ' '.join(sentences)
    words = [[w for w in re.findall(r'\w+', s.casefold()) if len(w) > 3] for s in sentences]
    frequency = Counter(w for group in words for w in set(group))
    def score(i):
        return sum(frequency[w] - 1 for w in set(words[i])) / (len(words[i]) + 5) if words[i] else 0
    chosen = sorted(sorted(range(len(sentences)), key=score, reverse=True)[:count])
    return ' '.join(sentences[i] for i in chosen)


@dataclass
class Loaded:
    model: object
    tokenizer: object
    taxonomy: object
    order: list
    length: int
    mixed: bool


class Engine:
    """Finds finished runs in a directory and keeps the most recent ones in memory."""

    def __init__(self, runs, data, keep=2, device='cpu'):
        self.runs, self.data, self.keep, self.device = Path(runs), Path(data), keep, device
        self.cache, self.lock = OrderedDict(), threading.Lock()

    def available(self):
        """Runs that finished testing. A run that is still training has no test score yet."""
        result = {}
        for file in sorted(self.runs.glob('*/metrics.json')):
            report = json.loads(file.read_text(encoding='utf-8'))
            if 'test' in report and (file.parent/'model.pt').exists():
                result[file.parent.name] = dict(
                    name=file.parent.name, dataset=report['dataset'], encoder=report['settings']['encoder'],
                    graph=report['settings']['graph'], micro_f1=report['test']['micro_f1'],
                    macro_f1=report['test']['macro_f1'])
        return result

    def load(self, name):
        if name not in self.available():
            raise KeyError(name)
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from htc.methods.hgclr.model import HGCLR
        report = json.loads((self.runs/name/'metrics.json').read_text(encoding='utf-8'))
        settings, revision = report['settings'], report['revision']
        taxonomy = read_taxonomy(self.data/report['dataset']/'taxonomy.json')
        order = list(taxonomy.nodes)
        tokenizer = AutoTokenizer.from_pretrained(settings['encoder'], revision=revision)
        config = AutoConfig.from_pretrained(settings['encoder'], revision=revision)
        names = torch.zeros(len(order), 1, dtype=torch.long)  # label names are needed for training only
        model = HGCLR(AutoModel.from_config(config, add_pooling_layer=False), taxonomy,
                      names, names + 1, settings['graph'])
        model.load_state_dict(torch.load(self.runs/name/'model.pt', map_location='cpu', weights_only=True))
        loaded = Loaded(model.eval().to(self.device), tokenizer, taxonomy, order, settings['length'],
                        report['dataset'].startswith(MIXED_DEPTH))
        self.cache[name] = loaded
        while len(self.cache) > self.keep:
            self.cache.popitem(last=False)
        return loaded

    def classify(self, name, text):
        import torch
        with self.lock:
            start = time.perf_counter()
            run = self.load(name)
            ids = run.tokenizer(text, add_special_tokens=False, verbose=False)['input_ids']
            parts = [run.tokenizer.build_inputs_with_special_tokens(p) for p in windows(ids, run.length - 2)]
            batch = run.tokenizer.pad({'input_ids': parts}, return_tensors='pt').to(self.device)
            with torch.inference_mode():
                logits = run.model(batch['input_ids'], batch['attention_mask'])
            # Average over windows, weighted by their length, so long articles are read in full.
            weight = batch['attention_mask'].sum(1, keepdim=True).float()
            values = ((logits.sigmoid() * weight).sum(0) / weight.sum()).tolist()
            seconds = time.perf_counter() - start
        probability = dict(zip(run.order, values))
        path = best_path(probability, run.taxonomy, run.mixed)
        siblings = [run.taxonomy.get_roots(), *(run.taxonomy.get_children(i) for i in path[:-1])]
        levels = [[dict(id=i, name=run.taxonomy.nodes[i].name, probability=round(probability[i], 4))
                   for i in sorted(options, key=probability.get, reverse=True)[:3]] for options in siblings]
        return dict(model=name, path=path, names=[run.taxonomy.nodes[i].name for i in path],
                    confidence=round(probability[path[-1]], 4), levels=levels, tokens=len(ids),
                    windows=len(parts), truncated=len(ids) > WINDOWS * (run.length - 2),
                    milliseconds=round(1000 * seconds))


def read_taxonomy(file):
    from htc.taxonomy import Node, TaxonomyManager
    nodes = json.loads(file.read_text(encoding='utf-8'))['nodes']
    return TaxonomyManager({n['id']: Node(n['id'], n['name'], tuple(n['parents'])) for n in nodes},
                           {n['id']: n['children'] for n in nodes if 'children' in n})
