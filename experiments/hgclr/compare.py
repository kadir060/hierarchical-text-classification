"""Compare finished original and Turkish HGCLR runs on the same test documents."""
import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.hgclr.run_all import DATASETS
from htc.datasets import load_dataset
from htc.evaluation import scores


def counts(gold, predicted):
    a, b = {x for p in gold for x in p}, {x for p in predicted for x in p}
    return len(a & b), len(a) + len(b)


def interval(first, second, repeats=2000, seed=42):
    """95% paired bootstrap interval of the Micro-F1 difference second - first."""
    pairs = torch.tensor([[*a, *b] for a, b in zip(first, second)], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    found = []
    for _ in range(repeats):
        a, b, c, d = pairs[torch.randint(len(pairs), (len(pairs),), generator=generator)].sum(0).tolist()
        found.append(2 * c / d - 2 * a / b)
    found.sort()
    return found[int(.025 * repeats)], found[int(.975 * repeats) - 1]


def main(data, runs, out):
    table, differences = [], []
    for name in DATASETS:
        files = {v: runs/f'{name}-{v}'/'test.jsonl' for v in ('original', 'turkish')}
        if not all(f.exists() for f in files.values()):
            print('not finished:', name)
            continue
        dataset, cells = load_dataset(data/name), {}
        for version, file in files.items():
            rows = [json.loads(line) for line in file.open(encoding='utf-8')]
            predicted = {r['document_id']: [tuple(p) for p in r['predicted_paths']] for r in rows}
            report = json.loads((file.parent/'metrics.json').read_text(encoding='utf-8'))
            for split in ('test', 'pilot_100'):
                chosen = [d for d in dataset.select(split) if d.features.id in predicted]
                s = scores(((d.paths, predicted[d.features.id]) for d in chosen), dataset.taxonomy)
                n = s['documents']
                table.append([name, version, split, n, *(f'{s[k]:.4f}' for k in ('micro_f1', 'macro_f1')),
                              *(f'{s[k] / n:.4f}' for k in ('exact', 'valid', 'abstained')),
                              report['documents']['train'], report['best_epoch'],
                              round(sum(e['train_seconds'] for e in report['epochs']) / 60)])
            cells[version] = {d.features.id: counts(d.paths, predicted[d.features.id]) for d in dataset.select('test')}
        keys = list(cells['original'])
        pair = [[cells[v][k] for k in keys] for v in ('original', 'turkish')]
        low, high = interval(*pair)
        f1 = [2 * sum(x for x, _ in cells[v].values()) / sum(y for _, y in cells[v].values()) for v in ('original', 'turkish')]
        differences.append([name, f'{f1[1] - f1[0]:+.4f}', f'{low:+.4f}', f'{high:+.4f}'])
    out.mkdir(parents=True, exist_ok=True)
    for file, header, rows in (
            ('results.csv', 'dataset version split documents micro_f1 macro_f1 exact_rate valid_rate empty_rate '
                            'train_documents best_epoch train_minutes', table),
            ('differences.csv', 'dataset turkish_minus_original_micro_f1 low high', differences)):
        with (out/file).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerows([header.split(), *rows])
        print((out/file).read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='data/processed')
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, default=Path('experiments/hgclr'))
    args = parser.parse_args()
    main(args.data, args.runs, args.out)
