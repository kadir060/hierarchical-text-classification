"""Validate RCV1-v2 topic annotations and import local news releases."""
import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.datasets import load_dataset, require, text

SHA = '2a98e5e5d8b770bded93afc8930d88299474317fe14181aee1466cc754d0d1c1'


def annotations(file):
    with gzip.open(file, 'rt', encoding='ascii') as stream:
        for uid, rows in groupby(map(str.split, stream), lambda r: r[1]):
            codes = set()
            for code, _, flag in rows:
                require(flag == '1' and code not in codes, uid)
                codes.add(code)
            yield uid, codes


def code_path(code):
    if code.endswith('CAT'):
        return (code,)
    parent = code[:-1] if code[1:].isdigit() and len(code) > 3 else code[0] + 'CAT'
    return (*code_path(parent), code)


def topics(file):
    require(hashlib.sha256(file.read_bytes()).hexdigest() == SHA, 'Unexpected qrels')
    codes = sorted({c for _, group in annotations(file) for c in group})
    ids = {c: i for i, c in enumerate(codes)}
    paths = {c: code_path(c) for c in codes}
    require(Counter(map(len, paths.values())) == {1:4, 2:55, 3:43, 4:1}, 'Depth counts')
    nodes = [dict(id=ids[c], name=c, parents=[ids[p] for p in path[-2:-1]])
             for c, path in paths.items()]
    labels = {}
    counts = Counter()
    for uid, group in annotations(file):
        ancestors = {a for c in group for a in paths[c][:-1]}
        require(ancestors <= group and uid not in labels, uid)
        labels[uid] = [[ids[a] for a in paths[c]] for c in sorted(group - ancestors)]
        counts[len(labels[uid])] += 1
    require(len(labels) == 804414, 'Document count')
    print('RCV1 path multiplicity', sorted(counts.items()))
    return nodes, labels


def convert(src, out, name, nodes, labels=None):
    require(not out.exists(), 'Output already exists')
    language = 'en' if name == 'rcv1' else 'tr'
    parts = {}
    seen = set()
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / name
        (root / 'splits').mkdir(parents=True)
        def dump(filename, obj):
            (root / filename).write_text(json.dumps(obj, ensure_ascii=False), encoding='utf8')
        dump('metadata.json', dict(name=name, version='1.0', taxonomy_version='1.0',
             schema_version=1, language=language, source_sha256=file_digest(src)
            ))
        dump('taxonomy.json', dict(dataset=name, version='1.0', nodes=nodes))
        with src.open(encoding='utf8') as stream, (root/'documents.jsonl').open('w', encoding='utf8') as f:
            for line in stream:
                row = json.loads(line)
                uid, split = row['id'], row['split']
                require(text(uid) and uid not in seen and split in ('train','development','test'), str(uid))
                seen.add(uid)
                if labels is not None:
                    require(uid in labels and 'paths' not in row, uid)
                    paths = labels[uid]
                else:
                    paths = row['paths']
                    require(paths and all(len(p)==3 for p in paths), uid)
                key = name + ':' + uid
                parts.setdefault(split, []).append(key)
                doc = dict(id=key, language=language, text=row['text'], paths=paths,
                           title=row.get('title'), metadata=row.get('metadata', {}))
                f.write(json.dumps(doc, ensure_ascii=False)+'\n')
        if labels is not None:
            require(len(seen)==len(labels), 'Incomplete RCV1 join')
        require('test' in parts, 'Missing test partition')
        if len(parts['test']) >= 100:
            parts['pilot_100'] = random.Random(42).sample(parts['test'], 100)
            parts['smoke_10'] = parts['pilot_100'][:10]
        for split, keys in parts.items():
            dump('splits/'+split+'.json', dict(name=split, document_ids=keys))
        load_dataset(root)
        root.rename(out)


def file_digest(src):
    with src.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['rcv1','trt_haber'])
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    raw = Path('data/raw') / args.name
    if args.name == 'rcv1':
        nodes, labels = topics(raw/'topics.gz')
    else:
        if args.audit:
            parser.error('--audit applies only to RCV1 topics')
        nodes = json.loads((raw/'taxonomy.json').read_text(encoding='utf8'))['nodes']
        labels = None
    if not args.audit:
        convert(raw/'articles.jsonl', Path('data/processed')/args.name, args.name, nodes, labels)
