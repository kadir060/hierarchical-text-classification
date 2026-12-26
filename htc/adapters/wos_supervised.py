"""Add training and development abstracts to the HiEPS WOS evaluation release.

The published HiEPS files hold evaluation documents only. The remaining abstracts come from
the original WOS-46985 workbook (Kowsari et al. 2017). Every evaluation text is excluded.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.adapters import wos
from htc.adapters._hieps import save
from htc.adapters.interpress import partitions
from htc.datasets import load_dataset, require

NAME = 'wos_supervised'
SOURCE = 'https://data.mendeley.com/datasets/9rw3vkcfy4/6'
SHA256 = 'f9035c56d27d5a7b534e1620e371b0d9b9579476ce163fcc5e894a837439b367'
HEADER = ('Y1', 'Y2', 'Y', 'Domain', 'area', 'keywords', 'Abstract')
DOMAINS = {'cs': 'computer science', 'medical': 'medical science', 'civil': 'civil engineering',
           'ece': 'electrical engineering', 'biochemistry': 'biochemistry',
           'mae': 'mechanical engineering', 'psychology': 'psychology'}
# HiEPS merges these source areas into another category. Follow the benchmark labels so that
# training and evaluation share one label space. All other areas match by name.
RELABELED = {
    ('civil', 'highway network system'): 'geotextile',
    ('ece', 'electrical generator'): 'analog signal processing',
    ('ece', 'satellite radio'): 'electric motor',
    ('medical', 'depression'): 'atrial fibrillation',
    ('medical', 'schizophrenia'): 'bipolar disorder',
}


def clean(value):
    return ' '.join(str(value).casefold().split())


def text_key(value):
    """Ignore case, spacing and punctuation. The two releases differ in all three."""
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', value).casefold())


def category(domain, area, labels):
    """Return the shared path, or None when the area is outside the HiEPS taxonomy."""
    domain, area = clean(domain), clean(area)
    require(domain in DOMAINS, f'Unknown domain {domain}')
    return labels.get((DOMAINS[domain], RELABELED.get((domain, area), area)))


def label_paths(taxonomy):
    return {tuple(taxonomy.nodes[i].name for i in path): path
            for leaf in taxonomy.get_leaves() for path in taxonomy.get_paths(leaf)}


def select(rows, evaluation, labels, stats):
    """Yield (row number, text, path) for training. evaluation maps text keys to gold paths."""
    kept, conflicts, found, agrees = {}, set(), set(), set()
    for number, (domain, area, text) in enumerate(rows):
        require(isinstance(text, str) and text.strip(), f'Empty abstract {number}')
        key, path = text_key(text), category(domain, area, labels)
        if key in evaluation:
            stats['evaluation_overlap'] += 1
            found.add(key)
            if path == evaluation[key]:
                agrees.add(key)
        elif path is None:
            stats['outside_taxonomy'] += 1
        elif key in kept:
            stats['duplicate'] += 1
            if kept[key][2] != path:
                conflicts.add(key)
        else:
            kept[key] = number, text.strip(), path
    stats.update(label_conflict=len(conflicts), evaluation_texts_found=len(found),
                 evaluation_label_agrees=len(agrees))
    for key, row in kept.items():
        if key not in conflicts:
            yield row


def workbook(source):
    import openpyxl
    with source.open('rb') as file:
        require(hashlib.file_digest(file, 'sha256').hexdigest() == SHA256, 'Unexpected workbook')
    rows = openpyxl.load_workbook(source, read_only=True).active.values
    require(next(rows) == HEADER, 'Unexpected columns')
    for row in rows:
        yield row[3], row[4], row[6]


def convert(hieps, source, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)/'wos'
        base = wos.convert(hieps, root)
        labels = label_paths(base.taxonomy)
        evaluation = {text_key(d.features.text): d.paths[0] for d in base.documents.values()}
        require(len(evaluation) == len(base.documents), 'Evaluation texts are not unique')
        stats, groups = Counter(), {}
        with (root/'documents.jsonl').open('a', encoding='utf-8') as stream:
            for number, text, path in select(workbook(source), evaluation, labels, stats):
                key = f'wos:kowsari:{number}'
                groups.setdefault(path[-1], []).append(key)
                print(json.dumps(dict(id=key, language='en', text=text, paths=[path],
                                      metadata={'source_row': number}), ensure_ascii=False), file=stream)
        require(stats['evaluation_texts_found'] == len(evaluation), 'Some evaluation texts were not found')
        # One evaluation row deviates from the relabeling above. Its published label is kept.
        require(stats['evaluation_label_agrees'] == len(evaluation) - 1, 'Label mapping drift')
        parts = partitions(groups, base.splits['test'])
        for name in ('train', 'development'):
            save(root/'splits'/f'{name}.json', dict(name=name, document_ids=parts[name], seed=42))
        for name in ('pilot_100', 'smoke_10'):
            require(parts[name] == base.splits[name], f'{name} drift')
        taxonomy = json.loads((root/'taxonomy.json').read_text(encoding='utf-8'))
        save(root/'taxonomy.json', dict(taxonomy, dataset=NAME))
        save(root/'metadata.json', dict(base.metadata, name=NAME, training_source=SOURCE,
             training_sha256=SHA256, num_documents=len(base.documents) + sum(map(len, groups.values())),
             split_sizes={k: len(v) for k, v in parts.items()}, exclusions=stats))
        dataset = load_dataset(root)
        root.rename(output)
    return dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hieps', type=Path, help='HiEPS/data/wos directory')
    parser.add_argument('workbook', type=Path, help='WOS-46985 Meta-data/Data.xlsx')
    parser.add_argument('--output', type=Path, default=Path('data/processed')/NAME)
    args = parser.parse_args()
    result = convert(args.hieps, args.workbook, args.output)
    print(args.output, result.metadata['split_sizes'], result.metadata['exclusions'])
