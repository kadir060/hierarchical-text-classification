"""Build paired Turkish and English DergiPark views under scenario E only."""
import argparse
import hashlib
import json
import random
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


from htc.datasets import require

LANGS = ('tr', 'en')
SPLITS = {'train':'train', 'dev':'development', 'test':'test'}


def resolve(tags, nodes, names):
    from htc.adapters.dergipark_audit import normalize
    keys = set(map(normalize, tags)) - {''}
    if not keys:
        return 'no_tags', None
    candidates = [names.get(k, set()) for k in keys]
    ids = {i for group in candidates if len(group) == 1 for i in group}
    if not ids:
        return 'no_unique_match', None
    if any(len(group) > 1 for group in candidates):
        return 'ambiguous', None
    parents = {p for i in ids for p in nodes[i]['path'][:-1]}
    terminal = ids - parents
    if len(terminal) != 1:
        return 'multiple_paths', None
    if not all(candidates):
        return 'unknown_extra', None
    return 'kept', nodes[terminal.pop()]['path']


def build(source, output):
    import pyarrow.parquet as pq
    from htc.adapters.dergipark_audit import save, taxonomy
    output.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        if (output/f'dergipark_{lang}').exists():
            raise FileExistsError('Choose a fresh output directory for both views')
    ref = Path(__file__).resolve().parents[2]/'docs'/'dergipark_reference.json'
    hashes = json.loads(ref.read_text())['sha256']
    for name, digest in hashes.items():
        if name.endswith(('.xlsx','.parquet')):
            with (source/name).open('rb') as f:
                require(hashlib.file_digest(f,'sha256').hexdigest()==digest, name)
    nodes, names = taxonomy(source/'ukod_1.1.xlsx')
    # Display translation only. Do not add a new matching alias.
    if nodes[1305]['tr'] == 'Sosyal Hizmetler' and not nodes[1305]['en']:
        nodes[1305]['en'] = 'Social Services'
    stats, journals, seen, active, depths = {}, {}, set(), set(), Counter()
    parts = {name: [] for name in SPLITS.values()}
    with TemporaryDirectory(dir=output) as tmp:
        roots = {lang:Path(tmp)/f'dergipark_{lang}' for lang in LANGS}
        for root in roots.values():
            (root/'splits').mkdir(parents=True)
        with ExitStack() as stack:
            files = {k:stack.enter_context((v/'documents.jsonl').open('w',encoding='utf8'))
                     for k,v in roots.items()}
            for src, split in SPLITS.items():
                counts = Counter()
                for batch in pq.ParquetFile(source/f'{src}.parquet').iter_batches(2048):
                    for row in batch.to_pylist():
                        uid, code = row['id'], row['journal_code']
                        require(uid and uid not in seen and code, 'Bad source identifier')
                        seen.add(uid)
                        require(journals.setdefault(code,split)==split,'Journal leakage')
                        tags = (row['areas_tr'] or []) + (row['areas_en'] or [])
                        reason, path = resolve(tags,nodes,names)
                        counts[reason] += 1
                        if not path:
                            continue
                        parts[split].append(uid)
                        active.update(path)
                        depths[len(path)] += 1
                        metadata = {k:row[k] for k in ('journal_code','journal','doi','url','license','year')}
                        for lang, file in files.items():
                            text = row[f'abstract_{lang}']
                            require(text and text.strip(),uid)
                            doc = dict(id=uid, title=row[f'title_{lang}'], language=lang,
                                       text=text, paths=[path], metadata=metadata)
                            print(json.dumps(doc,ensure_ascii=False),file=file)
                stats[split] = counts
        parts['pilot_100'] = random.Random(42).sample(parts['test'],100)
        parts['smoke_10'] = parts['pilot_100'][:10]
        levels = [sum(nodes[i]['level']==j for i in active) for j in (1,2,3)]
        sizes = {k:len(v) for k,v in parts.items()}
        require(list(sizes.values())[:3]==[77472,5797,9936], 'Unexpected release counts')
        for lang, root in roots.items():
            labels = [dict(id=i,name=node[lang],parents=node['path'][-2:-1])
                      for i,node in nodes.items() if i in active]
            save(root/'taxonomy.json',dict(dataset=root.name,version='UKOD-1.1-E',nodes=labels))
            save(root/'metadata.json',dict(name=root.name,version='1.0',schema_version=1,
                 taxonomy_version='UKOD-1.1-E',language=lang,domain='academic',document_type='abstract',
                 source='musapeker/dergipark-tr-en-abstracts',scenario='E',classification_type='single_path',
                 hierarchy_type='tree',num_documents=sum(depths.values()),max_depth=3,
                 num_labels=len(active),labels_per_level=levels,depths=depths,split_sizes=sizes))
            save(root/'filter_counts.json',stats)
            for name,keys in parts.items():
                save(root/'splits'/f'{name}.json',dict(name=name,document_ids=keys))
        for root in roots.values():
            root.rename(output/root.name)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('data/processed'))
    args = parser.parse_args()
    print(build(args.source,args.output))
