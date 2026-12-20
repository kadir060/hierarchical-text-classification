"""Create a private one-upload notebook containing six smoke splits."""
import io
import argparse
from cohorts import LOCK, NAMES
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from build_colab import ROOT, bundle, notebook

parser = argparse.ArgumentParser()
parser.add_argument('--split',choices=['smoke_10','pilot_100','holdout_100'],default='smoke_10')
split = parser.parse_args().split
scale = split != 'smoke_10'
cohorts = json.loads(LOCK.read_text()) if scale else {}
names = NAMES
files = {'compare.py':(ROOT/'experiments/prompt/compare.py').read_bytes()}
for module in ('htc/evaluation.py','experiments/prompt/runner.py'):
    files[module] = (ROOT/module).read_bytes()
for name in names:
    with ZipFile(io.BytesIO(bundle(name,split,cohorts[name][split] if scale else None))) as z:
        for key in z.namelist():
            files[key.replace('data/',name+'/',1) if key.startswith('data/') else key] = z.read(key)
files.pop('reference.json',None)
buf = io.BytesIO()
with ZipFile(buf,'w') as z:
    for key in sorted(files):
        z.writestr(ZipInfo(key),files[key],compress_type=ZIP_DEFLATED)
book = notebook(buf.getvalue())
cells = book['cells'][:9]
def replace(i,src):
    if cells[i]['cell_type']=='code':
        compile(src,'cell','exec')
    cells[i]['source'] = src.splitlines(True)

replace(0,"""# HiEPS · V4 ve Hybrid · Altı veri seti · 10'ar belge
A100 seç ve tümünü çalıştır. Drive erişimini onayla. Bu notebook özel veri içerir.
Tek seçimler iki yöntem için ortak üretilir. Çok seçimlerde V4 ve V3 ayrı çalışır. WOS dahil tüm veriler kodlarla sınıflandırılır.
Kesintide aynı dosyayı yeniden çalıştır. Sonuçlar MyDrive/HiEPS altında tek ZIP olarak saklanır.""")
replace(4,"""import hashlib, io, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
work = Path(tempfile.mkdtemp())
tag = hashlib.sha256(payload).hexdigest()[:12]
with ZipFile(io.BytesIO(payload)) as z:
    z.extractall(work)
print(tag)
print(subprocess.check_output([sys.executable,'compare.py'],cwd=work,text=True))""")
replace(6,"""from google.colab import drive
drive.mount('/content/drive', force_remount=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3','accelerate>=1,<2'])
base = Path('/content/drive/MyDrive/HiEPS')
print(base/('compare-'+tag))""")
replace(7,"## 4 · Tek modelle altı deney ve sonuç ZIP'i\nHer veri setinin durumu aşağıda gösterilir. Hata olursa diğer veri setleri devam eder.")
replace(8,"""with subprocess.Popen([sys.executable,'-u','compare.py',str(base),tag],cwd=work,
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
    for line in proc.stdout:
        print(line,end='',flush=True)
    if proc.wait():
        raise RuntimeError('Deneyler eksik. Yukarıdaki hata mesajını kontrol et.')
print('Tamamlandı:',base/('compare-'+tag+'.zip'))""")
cells[8]['source'] += ['\nimport pandas as pd\n',
    "folder=base/('compare-'+tag)\n",
    "stats=pd.read_csv(folder/'summary.csv')\n",
    "pvv=stats[stats.vote=='path_valid']\n",
    "assert len(pvv)==12 and pvv.outputs.sum()==960\n",
    "display(pvv[['dataset','arm','micro_f1','exact','valid','abstained','seconds','calls','malformed']])\n",
    "display(pd.read_csv(folder/'unique_cost.csv'))\n"]
compile(''.join(cells[8]['source']),'summary','exec')
if scale:
    replace(0,f'''# HiEPS · {split} · 6 × 100 belge
Özel veri içerir. İlk hücrede onaylanan yöntemi seç. Bağımsız testi yalnızca kararlar dondurulduktan sonra çalıştır.
Kesintide aynı yöntem ve GPU ile yeniden başlat. Drive kayıtları korunur.''')
    replace(1,'''ARM = "Seç" #@param ["Seç", "V4", "Hybrid"]
if ARM not in ("V4","Hybrid"):
    raise ValueError("Önce yöntemi seç.")
''' + ''.join(cells[1]['source']))
    replace(4,''.join(cells[4]['source']).replace('print(tag)',f'''
split = {split!r}
tag += '-' + split + '-' + ARM
print(tag)''').replace("'compare.py']","'compare.py','check',tag,split,ARM]"))
    replace(8,''.join(cells[8]['source']).replace('str(base),tag]', 'str(base),tag,split,ARM]').replace('==12 and pvv.outputs.sum()==960','==6 and pvv.outputs.sum()==4800'))
book['cells'] = cells
out = ROOT/'results/HiEPS_V4_Hybrid_smoke_10.ipynb'
if scale:
    out = ROOT/f'results/HiEPS_{split}.ipynb'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(book,ensure_ascii=False))
print(out)
