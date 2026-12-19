"""Build a deterministic Interpress sample, excluding exact test duplicates."""
import csv, hashlib, io, json, random, sys, zipfile
from collections import defaultdict
from pathlib import Path

def sample(path, out):
    csv.field_size_limit(16000000)
    seen, groups = set(), defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for split in ('test','train'):
            with z.open(f'interpress_news_category_tr_270k_{split}.tsv') as f:
                rows = csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'),delimiter='\t',quoting=csv.QUOTE_NONE)
                for row in rows:
                    text = row['Content'].strip()
                    digest = hashlib.sha256(text.encode()).digest()
                    if not text or digest in seen:
                        continue
                    seen.add(digest)
                    if split == 'train':
                        k = int(row['CategoryCode'])
                        groups[k].append((row['ID'],row['Category'],row['Title'].strip(),text[:6000]))
    assert sorted(groups) == list(range(17))
    rng = random.Random(42)
    with (out/'sample.jsonl').open('w') as f, (out/'ids.csv').open('w') as g:
        writer = csv.writer(g)
        writer.writerow(['id','code','category'])
        for k in sorted(groups):
            for uid,label,title,content in rng.sample(groups[k],500):
                writer.writerow([uid,k,label])
                print(json.dumps(dict(id=uid,code=k,text=title+'\n'+content),ensure_ascii=False),file=f)

if __name__ == '__main__':
    out = Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    sample(sys.argv[1],out)
