"""Package only the requested split with the local shared HiEPS implementation."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def bundle(dataset, split, cohort=None):
    folder = ROOT/'data/processed'/dataset
    manifest = (json.dumps(dict(name=split,document_ids=cohort)).encode() if cohort is not None else
                (folder/'splits'/f'{split}.json').read_bytes())
    ids = json.loads(manifest)['document_ids']
    expected = {'smoke_10':10,'pilot_100':100,'holdout_100':100}[split]
    if len(set(ids))!=expected or len(ids)!=expected:
        raise ValueError('Incorrect split size')
    wanted = set(ids)
    rows = {}
    with (folder/'documents.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                rows[row['id']] = {k:row[k] for k in ('id','text','language','paths','title') if k in row}
    files = {'data/documents.jsonl':''.join(json.dumps(rows[i])+'\n' for i in ids),
             f'data/splits/{split}.json':manifest}
    for name in ('taxonomy.json','metadata.json'):
        files['data/'+name] = (folder/name).read_bytes()
    for pattern in ('htc/__init__.py','htc/__main__.py','htc/datasets.py','htc/taxonomy.py',
                    'htc/methods/__init__.py','htc/methods/hieps/*.py'):
        for p in ROOT.glob(pattern):
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    pilot = ROOT/'results/wos100_qwen14b_results.zip'
    if dataset=='wos' and pilot.exists() and split!='holdout_100':
        with ZipFile(pilot) as z:
            old = list(map(json.loads,z.read('documents.jsonl').splitlines()))
            assert ids==[d['id'] for d in old[:expected]]
            hashes = {}
            for i,uid in enumerate(ids):
                assert old[i]['text']==rows[uid]['text']
                for path in sorted(x for x in z.namelist() if x.startswith(f'{i:03}_')):
                    r = json.loads(z.read(path))
                    assert r['id']==uid
                    for j,c in enumerate(r['calls']):
                        hashes[f"{uid}/{r['strategy']}/{j}"] = hashlib.sha256(c['raw'].encode()).hexdigest()
            files['reference.json'] = json.dumps(hashes)
    buf = io.BytesIO()
    with ZipFile(buf,'w') as z:
        for name in sorted(files):
            z.writestr(ZipInfo(name),files[name],compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def notebook(payload=None):
    cells = []
    def cell(src,md=False):
        c = dict(cell_type='markdown' if md else 'code',metadata={},source=src.strip().splitlines(True))
        if not md:
            compile(src.strip(),'cell','exec')
            c.update(outputs=[],execution_count=None)
        cells.append(c)

    cell("""# HiEPS · Qwen2.5-14B-Instruct
Önce yalnızca GPU kontrolünü çalıştır. A100 40 GB veya daha büyük BF16 GPU seç.
Sonraki hücreleri sırayla çalıştır. Model indirmesi yaklaşık 30 GB. Drive erişimi ve GPU kotası gerekir.
Aynı deney klasöründeki çağrılar tekrar kullanılabilir. Verileri ve sonuçları özel tut.""",True)
    cell("""import torch
if not torch.cuda.is_available():
    raise RuntimeError("Çalışma zamanı türünden A100 seç.")
free = torch.cuda.mem_get_info()[0]/2**30
print(torch.cuda.get_device_name(), round(free,2), "GiB free", "BF16:", torch.cuda.is_bf16_supported())
if free < 35 or not torch.cuda.is_bf16_supported():
    raise RuntimeError("En az 35 GiB boş BF16 GPU belleği gerekiyor.")""")
    cell("## 2 · Veri ve kod paketi\n"+("Paket bu dosyada gömülü." if payload else
         "Kendi oluşturduğun HiEPS girdi ZIP dosyasını seç. Paket çalıştırılabilir Python kodu içerir."),True)
    if payload:
        src = "import base64\npayload = base64.b64decode("+repr(base64.b64encode(payload).decode())+")"
    else:
        src = """from google.colab import files
(payload,) = files.upload().values()"""
    cell(src)
    cell("""import hashlib, io, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
work = Path(tempfile.mkdtemp())
tag = hashlib.sha256(payload).hexdigest()[:12]
with ZipFile(io.BytesIO(payload)) as z:
    z.extractall(work)
folder = work/'data'
meta = json.loads((folder/'metadata.json').read_text())
(split_file,) = list((folder/'splits').glob('*.json'))
split = split_file.stem
ids = json.loads(split_file.read_text())['document_ids']
name = meta['name']
subprocess.run([sys.executable,'-m','htc','data'],cwd=work,check=True)
print(name, split, len(ids), ids[0], tag)""")
    cell("## 3 · Drive ve kurulum\nİlk çalıştırmada Drive erişimini onayla. Eski pilotun klasörüne yazılmaz.",True)
    cell("""from google.colab import drive
drive.mount('/content/drive', force_remount=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3','accelerate>=1,<2'])
out = Path('/content/drive/MyDrive/HiEPS/shared-v1')/f'{name}-{split}-{tag}'
print(out)""")
    cell("## 4 · Sekiz strateji ile gerçek üretim\nKesinti olursa aynı paketle yeniden çalıştır. Hücre tamamlanınca değerlendirmeye geç.",True)
    cell("""subprocess.run([sys.executable,'-u','-m','htc.methods.hieps','data',
                '--split',split,'--out',str(out)],cwd=work,check=True)""")
    cell("## 5 · Sonuç kontrolü ve ZIP\nHam yanıtlar yalnızca üretim tamamlandıktan sonra varsa eski pilotun özetleriyle karşılaştırılır.",True)
    cell("""import shutil
rows = list(map(json.loads,(out/'predictions.jsonl').read_text().splitlines()))
docs = list(map(json.loads,(folder/'documents.jsonl').read_text().splitlines()))
assert [r['document_id'] for r in rows]==ids==[d['id'] for d in docs]
assert all(len(r['strategies'])==8 for r in rows)
stats = {k:sum(r['cost'][k] for r in rows) for k in rows[0]['cost']}
raw = {}
for r in rows:
    uid = r['document_id']
    directory = out/hashlib.sha256(uid.encode()).hexdigest()
    for f in directory.glob('*_*.json'):
        c = json.loads(f.read_text())
        assert c['id']==uid
        raw[f"{uid}/{c['strategy']}/{c['index']}"] = hashlib.sha256(c['raw'].encode()).hexdigest()
assert len(raw)==stats['calls']
ref = work/'reference.json'
if ref.exists():
    previous = json.loads(ref.read_text())
    stats['reference_calls'] = len(previous)
    stats['matching_raw_calls'] = sum(raw.get(k)==v for k,v in previous.items())
stats['outputs'] = 8*len(rows)
stats['documents'] = len(rows)
if all(len(d['paths'])==1 for d in docs):
    for mode in ('majority','path_valid'):
        hits = denom = exact = 0
        for d,r in zip(docs,rows):
            pred = [x for x in r[mode] if x!=-1]
            target = d['paths'][0]
            hits += len(set(pred)&set(target))
            denom += len(set(pred))+len(target)
            exact += pred==target
        stats[mode] = dict(micro_f1=2*hits/denom,exact=exact)
stats['valid_pvv'] = sum(bool(r['predicted_paths']) for r in rows)
(out/'summary.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
print(shutil.make_archive(str(out),'zip',out))""")
    return dict(nbformat=4,nbformat_minor=4,cells=cells,metadata=dict(accelerator='GPU',
                kernelspec=dict(name='python3',display_name='Python 3',language='python')))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset',nargs='?',default='wos',choices=['wos','amazon','dbpedia',
                     'interpress','dergipark_en','dergipark_tr','rcv1','trt_haber'])
    cli.add_argument('--split',choices=['smoke_10','pilot_100'],default='smoke_10')
    args = cli.parse_args()
    payload = bundle(args.dataset,args.split)
    dest = ROOT/'results'/f'HiEPS_{args.dataset}_{args.split}'
    dest.parent.mkdir(exist_ok=True)
    dest.with_suffix('.zip').write_bytes(payload)
    dest.with_suffix('.ipynb').write_text(json.dumps(notebook(payload),ensure_ascii=False))
    (ROOT/'notebooks/HiEPS.ipynb').write_text(json.dumps(notebook(),ensure_ascii=False,indent=1)+'\n')
    print(dest.with_suffix('.ipynb'))
