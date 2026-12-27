"""Train and evaluate HGCLR on a shared dataset with train, development and test splits."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from htc.datasets import load_dataset
from htc.evaluation import scores
from htc.methods.hgclr.model import HGCLR

BERTURK = 'dbmdz/bert-base-turkish-cased'
REVISION = 'b6e1de16c983e0f2c70664591ea3f22810072608'
PINNED = {BERTURK: REVISION, 'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594'}


def to_paths(labels, taxonomy):
    """Turn a predicted label set into paths. A label without its parent gives an invalid path."""
    labels, covered, paths = set(labels), set(), []
    for key in sorted(labels):
        path = [key]
        while (parents := taxonomy.get_parents(path[0])) and parents[0] in labels:
            path.insert(0, parents[0])
        covered.update(path[:-1])
        paths.append(tuple(path))
    return [path for path in paths if path[-1] not in covered]


class Batches:
    def __init__(self, rows, tokenizer, order, length, device):
        self.rows, self.tokenizer, self.length, self.device = rows, tokenizer, length, device
        self.position = {key: i for i, key in enumerate(order)}

    def label_counts(self):
        counts = torch.zeros(len(self.position))
        for row in self.rows:
            counts[[self.position[key] for key in {key for path in row.paths for key in path}]] += 1
        return counts

    def __call__(self, indices):
        rows = [self.rows[i] for i in indices]
        batch = self.tokenizer([r.features.text for r in rows], truncation=True, padding=True,
                               max_length=self.length, return_tensors='pt')
        targets = torch.zeros(len(rows), len(self.position))
        for i, row in enumerate(rows):
            for path in row.paths:
                targets[i, [self.position[key] for key in path]] = 1
        return (batch['input_ids'].to(self.device), batch['attention_mask'].to(self.device),
                targets.to(self.device))


def subset(rows, limit, seed):
    rows = list(rows)
    return rows if not limit or limit >= len(rows) else random.Random(seed).sample(rows, limit)


@torch.no_grad()
def predict(model, make, taxonomy, size, amp):
    model.eval()
    order = list(taxonomy.nodes)
    by_length = sorted(range(len(make.rows)), key=lambda i: len(make.rows[i].features.text))
    result = [None] * len(by_length)
    for start in range(0, len(by_length), size):
        chosen = by_length[start:start + size]
        ids, mask, _ = make(chosen)
        with torch.autocast('cuda', torch.float16, enabled=amp):
            logits = model(ids, mask)
        for i, row in zip(chosen, (logits > 0).cpu()):
            result[i] = to_paths([order[j] for j in row.nonzero().flatten().tolist()], taxonomy)
    return result


def evaluate(model, make, taxonomy, size, amp):
    start = time.perf_counter()
    predictions = predict(model, make, taxonomy, size, amp)
    report = scores(((r.paths, p) for r, p in zip(make.rows, predictions)), taxonomy)
    return dict(report, predict_seconds=round(time.perf_counter() - start, 1)), predictions


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device == 'cuda'
    data = load_dataset(args.dataset)
    taxonomy = data.taxonomy
    order = list(taxonomy.nodes)
    revision = args.revision or PINNED.get(args.encoder)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, revision=revision)
    encoder = AutoModel.from_pretrained(args.encoder, revision=revision, add_pooling_layer=False)
    if args.checkpointing:
        encoder.gradient_checkpointing_enable({'use_reentrant': False})
    names = tokenizer([taxonomy.nodes[key].name for key in order], add_special_tokens=False,
                      padding=True, return_tensors='pt')
    model = HGCLR(encoder, taxonomy, names['input_ids'], names['attention_mask'], args.graph,
                  args.gamma, args.contrast).to(device)
    splits = dict(train=args.train_limit, development=args.dev_limit, test=args.test_limit)
    make = {name: Batches(subset(data.select(name), limit, args.seed), tokenizer, order,
                          args.length, device) for name, limit in splits.items()}
    model.start_at_frequencies(make['train'].label_counts().to(device), len(make['train'].rows))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    args.out.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = dict(dataset=data.metadata['name'], version=data.metadata['version'],
                  taxonomy_version=data.metadata['taxonomy_version'], revision=revision,
                  settings=settings, documents={k: len(v.rows) for k, v in make.items()}, epochs=[])

    def save():
        (args.out/'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    best, stale = -1, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = torch.randperm(len(make['train'].rows)).tolist()
        steps = len(indices) // args.batch
        totals, start = {}, time.perf_counter()
        for step in range(steps):
            ids, mask, targets = make['train'](indices[step * args.batch:(step + 1) * args.batch])
            with torch.autocast('cuda', torch.float16, enabled=amp):
                loss, parts = model(ids, mask, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            for key, value in parts.items():
                totals[key] = totals.get(key, 0) + value
            if (step + 1) % 200 == 0:
                rate = (time.perf_counter() - start) / (step + 1)
                print(f'epoch {epoch} step {step + 1}/{steps} {rate:.2f} s/step',
                      {k: round(float(v) / (step + 1), 4) for k, v in totals.items()}, flush=True)
        seconds = round(time.perf_counter() - start, 1)
        dev, _ = evaluate(model, make['development'], taxonomy, args.eval_batch, amp)
        report['epochs'].append(dict(epoch=epoch, train_seconds=seconds, development=dev,
                                     losses={k: float(v) / steps for k, v in totals.items()}))
        print(f"epoch {epoch}: dev micro {dev['micro_f1']:.4f} macro {dev['macro_f1']:.4f}", flush=True)
        if dev['macro_f1'] > best:
            best, stale = dev['macro_f1'], 0
            report['best_epoch'] = epoch
            torch.save(model.state_dict(), args.out/'model.pt')
        else:
            stale += 1
        save()
        if stale >= args.patience:
            break
    model.load_state_dict(torch.load(args.out/'model.pt', map_location=device, weights_only=True))
    report['test'], predictions = evaluate(model, make['test'], taxonomy, args.eval_batch, amp)
    if amp:
        report['gpu'] = torch.cuda.get_device_name()
        report['peak_gpu_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    with (args.out/'test.jsonl').open('w', encoding='utf-8') as stream:
        for row, paths in zip(make['test'].rows, predictions):
            print(json.dumps(dict(document_id=row.features.id, predicted_paths=paths)), file=stream)
    save()
    print(json.dumps(report['test'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='New directory under results/hgclr')
    parser.add_argument('--encoder', default=BERTURK)
    parser.add_argument('--revision', help='Commit of another encoder. BERTurk and bert-base-uncased are pinned')
    parser.add_argument('--graph', choices=['bert', 'graphormer'], default='bert',
                        help='Start the graph encoder from the first encoder layer or at random as in the paper')
    parser.add_argument('--gamma', type=float, default=0.02, help='Token selection threshold for 141 labels, scaled by 141/k')
    parser.add_argument('--contrast', type=float, default=0.1, help='Contrastive loss weight')
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--eval-batch', type=int, default=32)
    parser.add_argument('--length', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpointing', action='store_true', help='Save memory at the cost of speed')
    for split in ('train', 'dev', 'test'):
        parser.add_argument(f'--{split}-limit', type=int, default=0, help='Random subset, 0 for all')
    main(parser.parse_args())
