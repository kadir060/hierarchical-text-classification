"""Build one private notebook from the verified WOS100 export."""
import hashlib
import io
import json
import random
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from build_colab import ROOT, bundle, notebook
sys.path.insert(0,str(ROOT))
from experiments.wos100.sweep import KEYS, check, load, write
from htc.methods.hieps.runtime import digest

HERE = ROOT/'experiments/wos100/controlled'
ARCHIVE = ROOT/'results/wos100_qwen14b_results.zip'


def package():
    with ZipFile(ARCHIVE) as z:
        order,_,_,saved,_ = load(z,ROOT/'data/processed/wos')
        calls = [json.loads(z.read(f'{i:03}_flatten_all.json'))['calls'][0] for i in range(100)]
    rng = random.Random(42)
    indices = sorted(i for limit,n in [(True,12),(False,8)] for i in
                     rng.sample([j for j,c in enumerate(calls) if c['limit']==limit],n))
    refs = []
    for i in indices:
        c = calls[i]
        check(c['seed']==int(digest(f'42:{order[i]}:flatten_all:0')[:8],16),'Seed mismatch')
        refs.append(dict(index=i,id=order[i],seed=c['seed'],limit=c['limit'],
                         input_tokens=c['input_tokens'],hash=digest(c['raw']),
                         others={k:saved[i,k] for k in KEYS if k!='flatten_all'}))
    manifest = [{k:r[k] for k in ('index','id','seed','limit')} for r in refs]
    lock = HERE/'manifest.csv'
    if lock.exists():
        import csv
        with lock.open() as f:
            check(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in manifest],
                  'Frozen sample changed')
    else:
        write(lock,manifest)
        lock.write_text(lock.read_text())
    with ZipFile(io.BytesIO(bundle('wos','pilot_100'))) as z:
        files = {k:z.read(k) for k in z.namelist() if k.startswith('htc/') or
                 k in ('data/taxonomy.json','data/metadata.json')}
        lines = z.read('data/documents.jsonl').splitlines()
    files['data/documents.jsonl'] = b'\n'.join(lines[i] for i in indices)+b'\n'
    files['data/splits/controlled_20.json'] = json.dumps(dict(name='controlled_20',
        document_ids=[order[i] for i in indices]))
    files['htc/evaluation.py'] = (ROOT/'htc/evaluation.py').read_bytes()
    files['refs.json'] = json.dumps(refs)
    files['runner.py'] = (HERE/'runner.py').read_bytes()
    buf = io.BytesIO()
    with ZipFile(buf,'w') as z:
        for key in sorted(files):
            z.writestr(ZipInfo(key),files[key],compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def build():
    payload = package()
    tag = hashlib.sha256(payload).hexdigest()[:12]
    book = notebook(payload)
    cells = book['cells'][:4]
    cells[0]['source'] = """# WOS · Flatten All · Kontrollü deney
20 belge × 12 koşul = 240 çağrı. Qwen2.5-14B BF16 için en az 35 GiB boş CUDA belleği gerekir.
İlk hücreyi kontrol et, ardından tümünü çalıştır ve Drive bağlantısını onayla.
Aynı dosyadan aynı GPU ve sürümlerle devam edebilirsin. Belgeler özeldir.

|Koşul|Tek değişiklik|
|---|---|
|F0|Orijinal prompt|
|F1|Doğrudan ilgili kategoriler|
|F2 / F3|Tek user mesajı / system + user|
|F4 / F9 / F10 / F11|Prompt üzerinden en fazla 10 / 3 / 5 / 20 isim|
|F5|JSON dizisi|
|F6|Greedy decoding|
|F7|Yalnızca listedeki adları üretme, tekrara izin var|
|F8|Üst kategori açıklaması|
""".splitlines(True)
    def add(src):
        compile(src,'cell','exec')
        cells.append(dict(cell_type='code',source=src.splitlines(True),metadata={},
                          execution_count=None,outputs=[]))
    add("""import hashlib, io, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
tag = hashlib.sha256(payload).hexdigest()[:12]
work = Path(tempfile.mkdtemp())
with ZipFile(io.BytesIO(payload)) as z:
    z.extractall(work)
refs = json.loads((work/'refs.json').read_text())
assert len(refs)==len({r['id'] for r in refs})==20
print(tag, '20 WOS · 240 çağrı · önceki limit sayısı',sum(r['limit'] for r in refs))
""")
    add("""from google.colab import drive
drive.mount('/content/drive')
base = Path('/content/drive/MyDrive/HiEPS')
print(base/('flatten20-'+tag))
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3','accelerate>=1,<2'])
""")
    add("""with subprocess.Popen([sys.executable,'-u','runner.py',str(base),tag],cwd=work,
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout:
        print(line,end='',flush=True)
    if proc.wait():
        raise RuntimeError('Deney eksik. Son hata mesajını incele.')
""")
    add("""import pandas as pd
folder = base/('flatten20-'+tag)
df = pd.read_csv(folder/'summary.csv')
assert len(df)==12 and df.documents.sum()==240
display(df[['version','avg_tokens','seconds','limit','invalid_fraction','duplicates','malformed',
            'cap_exceeded','strict_hit','parsed_hit','micro_f1','exact','reference_matches']])
print('F0 eşleşmesi',int(df.iloc[0].reference_matches),'/ 20')
print('ZIP',folder.with_suffix('.zip'))
""")
    book['cells'] = cells
    path = ROOT/'results/HiEPS_Flatten_All_WOS20.ipynb'
    path.write_text(json.dumps(book,ensure_ascii=False))
    print(path,tag)


if __name__=='__main__':
    build()
