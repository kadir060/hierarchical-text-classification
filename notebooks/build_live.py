"""Build a single-upload Colab demo, without evaluation texts or credentials."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'htc/__init__.py','htc/datasets.py','htc/evaluation.py','htc/taxonomy.py',
    'htc/methods/__init__.py','htc/methods/hieps_ss.py',
    'experiments/prompt/compare.py','experiments/prompt/runner.py','experiments/prompt/policies.py',
    'experiments/pilot/frozen_212.json','experiments/pilot/ss_plan.json',
    'experiments/holdout/comparison.csv','experiments/holdout/exits.csv',
    'experiments/holdout/contrasts.csv','experiments/hgclr/results.csv',
    'notebooks/strata_bridge.js'
]
FILES += ['htc/methods/hieps/'+m+'.py' for m in ('__init__','generic','runtime','templates','wos')]
FILES += ['htc/app/'+m+'.py' for m in ('__init__','engine','live','llm','server','news','store','research')]
FILES += ['htc/app/static/'+m for m in ('index.html','lab.js','lab.css','colab.js')]
FILES += ['data/processed/'+d+'/taxonomy.json' for d in
          ('wos','dbpedia','amazon','interpress','dergipark_tr','dergipark_en')]


def build():
    buf = io.BytesIO()
    with ZipFile(buf,'w') as z:
        for path in sorted(FILES):
            z.writestr(ZipInfo(path),(ROOT/path).read_bytes(),compress_type=ZIP_DEFLATED)
        for path in ('experiments/__init__.py','experiments/prompt/__init__.py'):
            z.writestr(ZipInfo(path),b'')
    payload = buf.getvalue()
    cells=[]
    def md(text):
        cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text):
        compile(text,'colab','exec')
        cells.append(dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=text.splitlines(True)))

    md("""# Strata · HiEPS V4 canlı sınıflandırma
Önce sadece ilk kod hücresini çalıştır. Tümünü çalıştırma. Drive ve API anahtarı gerekmez.
Kişisel veya gizli metin girmeyin. Gönderilen metin Colab GPU oturumunda işlenir.
Web arayüzüyle kullanım için ücretli ve pozitif compute unit bakiyesi olan bir oturum kullanın.
## 1 · GPU kontrolü""")
    code("""import torch
if not torch.cuda.is_available():
    raise RuntimeError('A100 GPU seçip tekrar bağlan.')
free = torch.cuda.mem_get_info()[0]/2**30
print(torch.cuda.get_device_name(), round(free,2), 'GiB free', 'BF16:',torch.cuda.is_bf16_supported())
if free < 35 or not torch.cuda.is_bf16_supported():
    raise RuntimeError('En az 35 GiB boş BF16 GPU gerekli. Model zaten yüklüyse ilk hücreyi tekrarlama.')""")
    md('## 2 · Kurulum ve altı kategori ağacı\nBu dosya kodu ve taksonomileri içerir. Eğitim veya test belgelerini içermez.')
    code("""import base64, hashlib, io, json, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==4.57.3','accelerate>=1,<2','fastapi>=0.110','uvicorn>=0.29'])""")
    code(f"""payload=base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(payload).hexdigest()!r}
work=Path(tempfile.mkdtemp())
with ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(work)
sys.path.insert(0,str(work))
from experiments.prompt.compare import GPU, NAMES, MODEL
from htc.app.engine import read_taxonomy
from htc.app.live import infer
trees={{n:read_taxonomy(work/'data/processed'/n/'taxonomy.json') for n in NAMES}}
print({{n:len(t.nodes) for n,t in trees.items()}})""")
    md('## 3 · Modeli bir kez yükle\nİlk indirme zaman alabilir. Bu hücre aynı GPU oturumunda mevcut modeli tekrar kullanır.')
    code("""if 'strata_gpu' not in globals():
    print('Yükleniyor',MODEL,flush=True)
    strata_gpu=GPU()
print('Hazır',MODEL,round(torch.cuda.memory_allocated()/2**30,2),'GiB')""")
    md('## 4 · Tek belgeyle gerçek AP testi\nBu hücrede metni veya yöntemi değiştirip tekrar deneyebilirsin. Sekiz stratejiye kadar devam etmesi mümkündür.')
    code("""dataset='interpress' #@param ["interpress","wos","amazon","dbpedia","dergipark_tr","dergipark_en"]
policy='AP tuned' #@param ["AP tuned","AP","Full","SS","212","214","all"]
text='Futbol takımının teknik direktörü, lig maçında alınan galibiyetin ardından futbolcuları tebrik etti. Maçın son golü penaltıdan geldi.' #@param {type:"string"}
answer=infer(dataset,trees[dataset],text,policy,strata_gpu)
print(json.dumps(answer['methods'],ensure_ascii=False,indent=2))
print(answer['execution'])""")
    md("""## 5 · Mac'teki Strata ile eşleş
Mac'te güncel siteyi 8000 portunda başlat. Aşağıdaki düğme yeni bir yerel sekme açar.
Kodu yalnızca bu sekmeye gir. Kod 2 dakika geçerlidir. Colab sekmesini açık tut.
Düğme çalışmazsa 6. bölümdeki gömülü arayüzü kullan. Oturumu bitirirken bağlantıyı kes ve GPU çalışma zamanını sil.""")
    code("""from google.colab import output
from IPython.display import JSON, Javascript, display
from htc.app.research import LOCK

def predict_live(name,text,policy):
    if not isinstance(name,str) or name not in trees:
        return JSON({'error':'Unknown dataset'})
    try:
        with LOCK:
            result=infer(name,trees[name],text,policy,strata_gpu)
        return JSON(json.loads(json.dumps(result)))
    except ValueError as exc:
        return JSON({'error':str(exc)})
    except Exception as exc:
        return JSON({'error':type(exc).__name__+' — Check the Colab session.'})

output.register_callback('strata.predict',predict_live)
display(Javascript((work/'notebooks/strata_bridge.js').read_text()))""")
    md("""## 6 · Yalnızca gerekirse alternatif bağlantı
Açılır pencere engellendiyse bu hücre Strata'yı Colab içinde açar. Classify → HiEPS V4 seç.
Aynı modeli kullanır. Mac'teki özel arşiv, HGCLR ağırlıkları ve geçmiş bu oturumda yoktur.""")
    code("""import os, threading, time, uvicorn
from google.colab import output
from htc.app import research
from htc.app.server import Poller, create_app
from htc.app.store import Store
from htc.app.engine import Engine
if 'strata_thread' not in globals() or not strata_thread.is_alive():
    os.environ['HIEPS_LIVE']='1'
    research.gpu=lambda: strata_gpu
    engine=Engine(work/'empty',work/'data/processed')
    store=Store(':memory:')
    web=create_app(engine,store,Poller(engine,store))
    strata_server=uvicorn.Server(uvicorn.Config(web,host='127.0.0.1',port=8765,access_log=False,log_level='error'))
    strata_thread=threading.Thread(target=strata_server.run,daemon=True)
    strata_thread.start()
    for _ in range(100):
        if strata_server.started: break
        time.sleep(.1)
    if not strata_server.started: raise RuntimeError('Strata başlatılamadı.')
output.serve_kernel_port_as_iframe(8765,height=850)""")
    return dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',
                kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)


if __name__=='__main__':
    out=ROOT/'results/Strata_Live_HiEPS.ipynb'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(),ensure_ascii=False))
    print(out,out.stat().st_size)
