"""Audit parallel abstracts without changing source records or partitions."""
import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path




def normalize(text):
    return ' '.join(text.casefold().replace('i\u0307', 'i').split())


def save(file, data):
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def taxonomy(source):
    import openpyxl
    rows = openpyxl.load_workbook(source, read_only=True).active.values
    for _ in range(3):
        next(rows)
    nodes, names, stack = {}, defaultdict(set), []
    for i, row in enumerate(rows, 4):
        level, tr, en = row[:3]
        level = int(level)
        if not (1 <= level <= 3 and level <= len(stack)+1 and tr and en):
            raise ValueError(f"Unexpected UKOD row {i}")
        stack = stack[:level-1] + [i]
        nodes[i] = dict(id=i, level=level, tr=tr.strip(), en=en.strip(), path=stack)
        for label in (tr,en):
            names[normalize(label)].add(i)
    return nodes, names


def audit(source, output):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    output.mkdir(parents=True, exist_ok=True)
    files = ['ukod_1.1.xlsx','train.parquet','dev.parquet','test.parquet','tokenizer.json']
    hashes = {}
    for name in files:
        with (source/name).open('rb') as f:
            hashes[name] = hashlib.file_digest(f,'sha256').hexdigest()
    nodes, names = taxonomy(source/files[0])
    save(output/'ukod.json',list(nodes.values()))
    report = dict(sha256=hashes, levels=Counter(n['level'] for n in nodes.values()),
                  ambiguous_keys=sum(len(v)>1 for v in names.values()),splits={})
    seen, active, journals = set(),set(),set()
    depth, issues, lengths = Counter(),Counter(),[[],[]]
    total_labels = multi = 0
    rng = random.Random(42)
    sample = []
    for split in ('train','dev','test'):
        counts = Counter()
        codes = set()
        columns = ['id','journal_code','abstract_tr','abstract_en','areas_tr','areas_en']
        for batch in pq.ParquetFile(source/f'{split}.parquet').iter_batches(4096,columns=columns):
            for uid,code,tr,en,tags_tr,tags_en in zip(*(c.to_pylist() for c in batch.columns)):
                if not uid or uid in seen or not code:
                    raise ValueError((uid,code))
                seen.add(uid)
                codes.add(code)
                counts['raw'] += 1
                if not (tr and tr.strip() and en and en.strip()):
                    counts['missing_abstract'] += 1
                    continue
                counts['identical_abstracts'] += tr.strip()==en.strip()
                tags = set(map(normalize,(tags_tr or [])+(tags_en or []))) - {''}
                labels = set()
                for name in tags:
                    candidates = names.get(name, set())
                    if len(candidates)==1:
                        labels.update(candidates)
                    else:
                        issues[name] += 1
                if not labels:
                    counts['no_tags' if not tags else 'unresolved'] += 1
                    continue
                counts['mapped'] += 1
                parents = {j for i in labels for j in nodes[i]['path'][:-1]}
                terminal = labels - parents
                multi += len(terminal)>1
                total_labels += len(labels | parents)
                active.update(labels | parents)
                depth[max(nodes[i]['level'] for i in labels)] += 1
                for arr,abstract in zip(lengths,(tr,en)):
                    arr.append(len(abstract.split()))
                n = len(lengths[0])
                if n <= 20000:
                    sample.append((uid,tr,en))
                else:
                    pos = rng.randrange(n)
                    if pos < 20000:
                        sample[pos] = (uid,tr,en)
        counts['journals'] = len(codes)
        counts['shared_journals'] = len(codes & journals)
        journals.update(codes)
        report['splits'][split] = dict(counts)
    report.update(raw=len(seen),mapped=n,excluded=len(seen)-n,active=Counter(nodes[i]['level'] for i in active),
                  multi=multi,multi_pct=round(100*multi/n,3),labels_per_doc=round(total_labels/n,4),
                  max_depth_counts=depth,max_depth_pct={k:round(100*v/n,3) for k,v in depth.items()},
                  median_words=list(map(statistics.median,lengths)),journals=len(journals))
    save(output/'audit.json',report)
    save(output/'unresolved.json',[dict(label=k,count=v,candidates=sorted(names.get(k,()))) for k,v in issues.most_common()])
    save(output/'sample_ids.json',[r[0] for r in sample])
    tokenizer = Tokenizer.from_file(str(source/'tokenizer.json'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for j,lang in enumerate(['tr','en'],1):
        sizes = [len(x.ids) for b in range(0,len(sample),256)
                 for x in tokenizer.encode_batch([r[j] for r in sample[b:b+256]])]
        report[lang+'_over512_pct'] = 100*sum(x>512 for x in sizes)/len(sizes)
    save(output/'audit.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    audit(args.source,args.output)
