"""Compare finished original and Turkish HGCLR runs on the same test documents."""
import argparse
import csv
import json
import random
from pathlib import Path

from experiments.hgclr.run_all import DATASETS
from htc.datasets import load_dataset
from htc.evaluation import scores


def counts(gold, predicted):
    a, b = {x for p in gold for x in p}, {x for p in predicted for x in p}
    return len(a & b), len(a) + len(b)


def interval(first, second, repeats=2000, seed=42):
    """95% paired bootstrap interval of the Micro-F1 difference second - first."""
    rng, n, found = random.Random(seed), len(first), []
    for _ in range(repeats):
        a = b = c = d = 0
        for i in rng.choices(range(n), k=n):
            a += first[i][0]
            b += first[i][1]
            c += second[i][0]
            d += second[i][1]
        found.append(2 * c / d - 2 * a / b)
    found.sort()
    return found[int(.025 * repeats)], found[int(.975 * repeats) - 1]


def main(data, runs, out, sample):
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
        if sample and sample < len(keys):  # keeps the bootstrap fast on Interpress
            keys = random.Random(42).sample(keys, sample)
        pair = [[cells[v][k] for k in keys] for v in ('original', 'turkish')]
        low, high = interval(*pair)
        f1 = [2 * sum(x for x, _ in cells[v].values()) / sum(y for _, y in cells[v].values()) for v in ('original', 'turkish')]
        differences.append([name, f'{f1[1] - f1[0]:+.4f}', f'{low:+.4f}', f'{high:+.4f}', len(keys)])
    out.mkdir(parents=True, exist_ok=True)
    for file, header, rows in (
            ('results.csv', 'dataset version split documents micro_f1 macro_f1 exact_rate valid_rate empty_rate '
                            'train_documents best_epoch train_minutes', table),
            ('differences.csv', 'dataset turkish_minus_original_micro_f1 low high bootstrap_documents', differences)):
        with (out/file).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerows([header.split(), *rows])
        print((out/file).read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='data/processed')
    parser.add_argument('runs', type=Path)
    parser.add_argument('--out', type=Path, default=Path('experiments/hgclr'))
    parser.add_argument('--sample', type=int, default=10_000)
    args = parser.parse_args()
    main(args.data, args.runs, args.out, args.sample)
