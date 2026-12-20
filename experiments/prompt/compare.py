"""Compare constrained and hybrid decoding on full documents, with shared singles."""
import csv
import json
import re
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.prompt.runner import Grammar, messages
from htc.datasets import load_dataset, require
from htc.evaluation import scores
from htc.methods.hieps import HiEPS, STRATEGIES
from htc.methods.hieps.runtime import MODEL, REVISION, Transformers, digest, save

NAMES = ('wos','dbpedia','amazon','interpress','dergipark_tr','dergipark_en')
ARMS = ('V4','Hybrid')
BUDGET = 64
CONTEXT = 8192
FIELDS = ('input_tokens','output_tokens','seconds','limit','malformed','empty','none')


def decode(raw,codes,multi):
    try:
        values = json.loads(raw)
    except ValueError:
        values = None
    none = values==['NONE']
    strict = none or (isinstance(values,list) and 0<len(values)<=(5 if multi else 1)
                      and all(isinstance(x,str) and x in codes for x in values)
                      and len(set(values))==len(values))
    # Freeze the lenient parser used for V3 in the matched prompt study.
    found = dict.fromkeys(re.findall(r'\b[PN]\d+\b',raw.upper()))
    accepted = [x for x in found if x in codes]
    return accepted if multi else accepted[:1], strict, none


class GPU:
    def __init__(self):
        self.backend = Transformers(MODEL,REVISION,'cuda',CONTEXT,BUDGET)

    def encode(self,args):
        return self.backend.tok.apply_chat_template(args,add_generation_prompt=True,
                                                   return_tensors='pt',return_dict=False)

    def generate(self,encoded,codes,multi,version,seed):
        import torch
        from transformers import set_seed
        b = self.backend
        ids = encoded.to(b.model.device)
        n = ids.shape[1]
        set_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        opts = {}
        if version=='V4':
            opts['prefix_allowed_tokens_fn'] = Grammar(b.tok,codes,multi,n,BUDGET)
        with torch.inference_mode():
            result = b.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=True,
                                      temperature=.5,max_new_tokens=BUDGET,
                                      pad_token_id=b.tok.eos_token_id,**opts)
        tokens = result[0,n:].tolist()
        raw = b.tok.decode(tokens,skip_special_tokens=True)
        return dict(raw=raw,input_tokens=n,output_tokens=len(tokens),
                    seconds=time.perf_counter()-start,limit=int(len(tokens)==BUDGET))


def cost(calls):
    return dict(calls=len(calls),**{k:sum(c[k] for c in calls) for k in FIELDS})


def compare_document(model,item,folder,gpu,first,arms=ARMS):
    folder.mkdir(exist_ok=True,parents=True)
    distinct = {}
    results = {}
    for arm in sorted(arms,key=lambda a:a!=first):
        calls = []
        def backend(uid,key,text):
            multi = key.endswith('_all')
            version = 'V3' if arm=='Hybrid' and multi else 'V4'
            index = 0
            def encode(prompt):
                args = messages(prompt,text,item.language=='tr',multi,version)
                return args,gpu.encode(args)

            def ask(prompt):
                nonlocal index
                codes = re.findall(r'(?m)^ *(?:L\d+ )?([PN]\d+) ',prompt)
                require(codes and len(set(codes))==len(codes),'Bad menu')
                args,ids = encode(prompt)
                require(ids.shape[1]+BUDGET<=CONTEXT,'Context overflow')
                signature = dict(uid=uid,strategy=key,version=version,index=index,
                                 seed=int(digest(f'42:{uid}:{key}:{index}')[:8],16),
                                 message_hash=digest(json.dumps(args)),codes=codes)
                name = f'{key}-{version}-{index}'
                path = folder/(name+'.json')
                if name in distinct:
                    record = distinct[name]
                elif path.exists():
                    record = json.loads(path.read_text())
                else:
                    record = dict(**signature,**gpu.generate(ids,codes,multi,version,signature['seed']))
                require(all(record[k]==v for k,v in signature.items()),'Checkpoint mismatch')
                accepted,strict,none = decode(record['raw'],codes,multi)
                require(strict or version=='V3','Invalid constrained output')
                record.update(malformed=int(not strict),empty=int(not accepted),none=int(none))
                if not path.exists():
                    save(path,record)
                distinct[name] = record
                calls.append(name)
                index += 1
                return record['raw']
            ask.fits = lambda p:encode(p)[1].shape[1]+BUDGET<=CONTEXT
            return ask
        result = model.predict(item,backend)
        result.update(call_ids=calls,cost=cost([distinct[n] for n in calls]))
        results[arm] = result
    for k in STRATEGIES:
        if len(arms)==2 and k.endswith('_single'):
            require(results['V4']['strategies'][k]==results['Hybrid']['strategies'][k],
                    'Single answers differ')
    return results,cost(list(distinct.values()))


def table(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def check_data(split='smoke_10'):
    size = 10 if split=='smoke_10' else 100
    for name in NAMES:
        d = load_dataset(name)
        require(d.metadata['name']==name and len(d.splits[split])==size,name)
        if name=='dergipark_tr':
            paired = [(x.features.id,x.paths) for x in d.select(split)]
        if name=='dergipark_en':
            require(paired==[(x.features.id,x.paths) for x in d.select(split)],'Pair mismatch')
        print(name,len(d.documents),len(d.nodes),flush=True)


def run(base,tag,versions,factory=GPU,split='smoke_10',arms=ARMS):
    require(arms==ARMS if split=='smoke_10' else (split in ('pilot_100','holdout_100') and len(arms)==1 and arms[0] in ARMS),'Invalid protocol')
    root = base/('compare-'+tag)
    root.mkdir(exist_ok=True,parents=True)
    meta = root/'run.json'
    config = dict(model=MODEL,revision=REVISION,context=CONTEXT,max_new=BUDGET,
                  temperature=.5,seed=42,tag=tag,**versions)
    if split!='smoke_10':
        config.update(split=split,arm=arms[0])
    if meta.exists():
        require(json.loads(meta.read_text())==config,'Restore original GPU and package versions')
    save(meta,config)
    gpu = factory()
    summary,unique,errors = [],[],{}
    for name in NAMES:
        try:
            data = load_dataset(name)
            # Use the common code-based engine even on WOS. The name baseline stays separate.
            classifier = HiEPS(data.taxonomy,'wos_codes' if name=='wos' else name)
            docs = list(data.select(split))
            dest = root/name
            pairs,resources = [],[]
            for i,d in enumerate(docs):
                pair,used = compare_document(classifier,d.features,dest/digest(d.features.id),gpu,arms[i%len(arms)],arms)
                pairs.append(pair)
                resources.append(used)
                print(name,i+1,'/',len(docs),used['calls'],'unique calls',round(used['seconds'],1),'s',flush=True)
            save(dest/'predictions.json',pairs)
            unique.append(dict(dataset=name,**{k:sum(x[k] for x in resources) for k in resources[0]}))
            for arm in arms:
                rows = [pair[arm] for pair in pairs]
                totals = {k:sum(r['cost'][k] for r in rows) for k in rows[0]['cost']}
                for method in ('path_valid','majority'):
                    metrics = scores([(d.paths,[r[method]] if r[method] else [])
                                      for d,r in zip(docs,rows,strict=True)],data.taxonomy)
                    summary.append(dict(dataset=name,arm=arm,vote=method,outputs=8*len(rows),
                                        **metrics,**totals))
                    if method=='path_valid':
                        print(arm,summary[-1],flush=True)
            table(root/'summary.csv',summary)
            table(root/'unique_cost.csv',unique)
        except Exception as e:
            errors[name] = repr(e)
            print(name,'FAILED',repr(e),flush=True)
    save(root/'errors.json',errors)
    archive = root.with_name(root.name+('-partial' if errors else '')+'.zip')
    with ZipFile(archive.with_suffix('.tmp'),'w',compression=ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv'):
                z.write(p,p.relative_to(root))
    archive.with_suffix('.tmp').replace(archive)
    print(archive,flush=True)
    require(not errors and len(summary)==2*len(NAMES)*len(arms),str(errors))


if __name__=='__main__':
    split,arms = (sys.argv[3],(sys.argv[4],)) if len(sys.argv)==5 else ("smoke_10",ARMS)
    check_data(split)
    if len(sys.argv)>1 and sys.argv[1]!='check':
        import torch
        import transformers
        run(Path(sys.argv[1]),sys.argv[2],dict(torch=str(torch.__version__),
            transformers=transformers.__version__,gpu=torch.cuda.get_device_name()),split=split,arms=arms)
