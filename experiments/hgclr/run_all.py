"""Train original and Turkish HGCLR on the same documents of every labeled dataset. Resumable per run."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

DATASETS = ('interpress', 'dergipark_tr', 'wos_supervised', 'dergipark_en')
VERSIONS = {
    'turkish': ['--encoder', 'dbmdz/bert-base-turkish-cased', '--graph', 'bert'],
    'original': ['--encoder', 'bert-base-uncased', '--graph', 'graphormer'],
}
# Sized for a 4 GB laptop GPU. The seed fixes the same training subset for both versions.
SETTINGS = ('--length 256 --checkpointing --batch 12 --epochs 5 --seed 42 '
            '--train-limit 18000 --dev-limit 2000').split()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='data/processed')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for version, options in VERSIONS.items():
            target = args.out/f'{dataset}-{version}'
            if (target/'test.jsonl').exists():
                continue
            if target.exists():  # keep an interrupted attempt for inspection
                target.rename(target.with_name(f'{target.name}-partial-{int(time.time())}'))
            print(f'== {target.name} {time.ctime()}', flush=True)
            code = subprocess.call([sys.executable, '-m', 'htc.methods.hgclr', str(args.data/dataset),
                                    '--out', str(target), *options, *SETTINGS])
            print(f'== {target.name} exit {code}', flush=True)
