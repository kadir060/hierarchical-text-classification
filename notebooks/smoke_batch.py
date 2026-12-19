"""Run the six embedded smoke splits in a single Colab process."""
import json
import shutil
import sys
from pathlib import Path

from htc.datasets import load_dataset, require
from htc.methods.hieps import HiEPS, STRATEGIES
from htc.methods.hieps.runtime import MODEL, REVISION, Session, Transformers, digest, save

NAMES = ('wos','dbpedia','amazon','interpress','dergipark_tr','dergipark_en')


def check_data():
    for name in NAMES:
        data = load_dataset(name)
        require(data.metadata['name']==name and len(data.splits['smoke_10'])==10,name)
        print(name,10,len(data.nodes),data.splits['smoke_10'][0],flush=True)


def previous_wos(base, manifest, docs):
    old = base/'shared-v1'/'wos-smoke_10-781489105bf9'
    if not (old/'summary.json').exists() or not Path('reference.json').exists():
        return None
    try:
        config = json.loads((old/'run.json').read_text())
        for k in manifest:
            if k not in ('context','torch','transformers','package'):
                require(config[k]==manifest[k],k)
        previous = json.loads(Path('reference.json').read_text())
        require(len(previous)==100,'reference size')
        rows = list(map(json.loads,(old/'predictions.jsonl').read_text().splitlines()))
        hashes = {}
        for doc,row in zip(docs,rows,strict=True):
            uid = doc.features.id
            require(row['document_id']==uid and set(row['strategies'])==set(STRATEGIES),uid)
            for f in (old/digest(uid)).glob('*_*.json'):
                c = json.loads(f.read_text())
                require(c['id']==uid and c['text_sha256']==digest(doc.features.text.replace('\n',' ')),uid)
                hashes[f"{uid}/{c['strategy']}/{c['index']}"] = digest(c['raw'])
        require(hashes==previous,'WOS hash mismatch')
        return old
    except (ValueError,KeyError,OSError,TypeError) as e:
        print('WOS cache rejected:',e,flush=True)
        return None


def summarize(rows,docs):
    require(len(rows)==len(docs)==10,'Incomplete split')
    require(all(set(r['strategies'])==set(STRATEGIES) for r in rows),'Missing strategy')
    result = {k:sum(r['cost'][k] for r in rows) for k in rows[0]['cost']}
    result.update(documents=len(rows),outputs=8*len(rows),
                  valid_pvv=sum(bool(r['predicted_paths']) for r in rows))
    for method in ('majority','path_valid'):
        correct = total = exact = 0
        for r,d in zip(rows,docs):
            require(len(d.paths)==1 and d.features.id==r['document_id'],'Alignment error')
            gold = d.paths[0]
            pred = tuple(x for x in r[method] if x!=-1)
            correct += len(set(pred)&set(gold))
            total += len(set(pred))+len(gold)
            exact += pred==gold
        result[method] = dict(micro_f1=2*correct/total,exact=exact)
    return result


def run(base,tag,settings,versions,factory=Transformers):
    root = base/('smoke-six-'+tag)
    root.mkdir(parents=True,exist_ok=True)
    model = None
    summary = {}
    errors = {}
    for name in NAMES:
        try:
            data = load_dataset(name)
            docs = list(data.select('smoke_10'))
            dest = root/name
            config = dict(**settings,**versions,dataset=name,version=data.metadata['version'],
                          taxonomy=digest((Path(name)/'taxonomy.json').read_text()),
                          ids=digest(json.dumps(data.splits['smoke_10'])),split='smoke_10',
                          protocol=1,seed=42,temperature=.5,package=tag)
            if not dest.exists() and name=='wos':
                old = previous_wos(base,config,docs)
                if old:
                    temp = root/'.wos-copy'
                    shutil.copytree(old,temp,dirs_exist_ok=True)
                    temp.rename(dest)
                    print('WOS: 100 verified reference calls reused.',flush=True)
            if (dest/'summary.json').exists():
                prior = json.loads((dest/'run.json').read_text())
                if prior.get('package')!=tag:
                    require(name=='wos' and prior.get('dataset')=='wos','Wrong run')
                rows = list(map(json.loads,(dest/'predictions.jsonl').read_text().splitlines()))
            else:
                if model is None:
                    print('Loading',settings['model'],flush=True)
                    model = factory(**settings)
                session = Session(dest,config,model)
                classifier = HiEPS(data.taxonomy,name)
                rows = []
                for doc in docs:
                    r = session.predict(classifier,doc.features)
                    rows.append(r)
                    print(name,len(rows),'/ 10',r['cost'],flush=True)
                tmp = dest/'predictions.tmp'
                tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                tmp.replace(dest/'predictions.jsonl')
            stats = summarize(rows,docs)
            if not (dest/'summary.json').exists():
                save(dest/'summary.json',stats)
            summary[name] = stats
            print(name,stats,flush=True)
        except Exception as e:
            errors[name] = repr(e)
            print(name,'FAILED',repr(e),flush=True)
        save(root/'batch.json',dict(results=summary,errors=errors))
    archive = shutil.make_archive(str(root if not errors else root.with_name(root.name+'-partial')),
                                  'zip',root)
    print(archive,flush=True)
    require(not errors,str(errors))


if __name__=='__main__':
    check_data()
    if len(sys.argv)>1:
        import torch
        import transformers
        run(Path(sys.argv[1]),sys.argv[2],
            dict(model=MODEL,revision=REVISION,device='cuda',context=8192,max_new=1000),
            dict(torch=str(torch.__version__),transformers=transformers.__version__))
