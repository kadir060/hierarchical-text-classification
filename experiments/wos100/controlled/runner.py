"""Matched WOS Flatten All experiment. Only the fresh target strategy is generated."""
import csv
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile, ZIP_DEFLATED

from htc.datasets import load_dataset, require
from htc.methods.hieps import STRATEGIES, vote
from htc.methods.hieps.runtime import MODEL, REVISION, Transformers, digest, save
from htc.methods.hieps.templates import TELE
from htc.methods.hieps.wos import WOS
from htc.evaluation import scores

CAPS = {'F4':10,'F9':3,'F10':5,'F11':20}
VERSIONS = tuple(f'F{i}' for i in range(12))
BUDGET = 1000


def messages(version, labels, parents, text):
    require(version in VERSIONS,'Unknown experiment')
    options = labels if version!='F8' else [
        f'{leaf} (parent: {root})' for leaf,root in zip(labels,parents,strict=True)]
    prompt = TELE['all'].format(', '.join(options))
    if version=='F1':
        prompt = prompt.replace('all possible','directly relevant')
    if version in CAPS:
        prompt += f'Return at most {CAPS[version]} category names. '
    if version=='F5':
        prompt = prompt.replace("Separate your choices by '||'.",
                                'Return your choices as a JSON array of strings.')
    if version=='F8':
        prompt += 'Return only the category names without the parent annotations. '
    text = text.replace('\n',' ')
    if version=='F2':
        return [dict(role='user',content=prompt+'\n\n'+text)]
    return [dict(role='system' if version=='F3' else 'user',content=prompt),
            dict(role='user',content=text)]


class NameMask:
    """Constrain names and delimiters, deliberately permitting repeated choices."""
    def __init__(self,tok,labels,start):
        self.start = start
        self.eos = tok.eos_token_id
        self.sep, = tok.encode('||',add_special_tokens=False)
        self.tree = {}
        for label in labels:
            ids = tok.encode(label,add_special_tokens=False)
            require(ids and tok.decode(ids)==label and self.sep not in ids,'Name encoding')
            node = self.tree
            for t in ids:
                node = node.setdefault(t,{})
            node[None] = True

    def allowed(self,tail):
        node = self.tree
        start = len(tail)-1
        while start>=0 and tail[start]!=self.sep:
            start -= 1
        for t in tail[start+1:]:
            node = node[t]
        return [t for t in node if t is not None]+([self.eos,self.sep] if None in node else [])

    def __call__(self,batch,ids):
        return self.allowed(ids[self.start:].tolist())


class GPU:
    def __init__(self):
        self.backend = Transformers(MODEL,REVISION,'cuda',8192,BUDGET)

    def generate(self,version,msg,labels,seed):
        import torch
        from transformers import set_seed
        b = self.backend
        ids = b.tok.apply_chat_template(msg,add_generation_prompt=True,return_tensors='pt',
                                        return_dict=False).to(b.model.device)
        n = ids.shape[1]
        require(n+BUDGET<=b.context,'Context overflow')
        opts = dict(do_sample=False) if version=='F6' else dict(do_sample=True,temperature=.5)
        set_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if version=='F7':
            opts['prefix_allowed_tokens_fn'] = NameMask(b.tok,labels,n)
        with torch.inference_mode():
            seq = b.model.generate(ids,attention_mask=torch.ones_like(ids),
                max_new_tokens=BUDGET,pad_token_id=b.tok.eos_token_id,**opts)
        tokens = seq[0,n:].tolist()
        raw = b.tok.decode(tokens,skip_special_tokens=True)
        return dict(raw=raw,seconds=time.perf_counter()-start,input_tokens=n,
                    output_tokens=len(tokens),limit=int(len(tokens)==BUDGET))


def parse(raw,version):
    if version=='F5':
        try:
            values = json.loads(raw)
        except ValueError:
            return [],False
        if not isinstance(values,list) or not all(isinstance(v,str) for v in values):
            return [],False
    else:
        values = raw.split('||')
    return [v.strip() for v in values if v.strip()],True


def table(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def analyze(records,docs,refs,engine):
    names = {s.lower() for s in engine.levels[1]}
    rows,summary = [],[]
    for version in VERSIONS:
        pairs = []
        group = []
        for i,(doc,ref) in enumerate(zip(docs,refs,strict=True)):
            r = records[i,version]
            fields,ok = parse(r['raw'],version)
            values = [v.lower() for v in fields]
            invalid = [j for j,v in enumerate(values,1) if v not in names]
            target = engine.names[doc.paths[0][-1]].lower()
            answer = '||'.join(fields) if version=='F5' else r['raw']
            _,layers = engine.run('flatten_all',lambda _:answer)
            pooled = {k:dict(layers=layers if k=='flatten_all' else ref['others'][k])
                      for k in STRATEGIES}
            path = vote(pooled,engine.tree,True)[1]
            pairs.append((doc.paths,[path]))
            base = records[i,'F0']
            group.append(dict(index=ref['index'],version=version,prior_limit=ref['limit'],
                input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],seconds=r['seconds'],
                limit=r['limit'],fields=len(values),invalid=len(invalid),malformed=int(not ok),
                first_invalid=invalid[0] if invalid else '',duplicates=len(values)-len(set(values)),
                cap_exceeded=int(version in CAPS and len(values)>CAPS[version]),
                strict_hit=int(target in values),parsed_hit=int(doc.paths[0][-1] in layers[1]),
                exact=int(tuple(path)==tuple(doc.paths[0])),
                delta_tokens=r['output_tokens']-base['output_tokens'],
                delta_seconds=r['seconds']-base['seconds'],
                reference_match=int(digest(r['raw'])==ref['hash']) if version=='F0' else ''))
        rows.extend(group)
        def total(key):
            return sum(row[key] for row in group)
        summary.append(dict(version=version,**scores(pairs,engine.tree),
            avg_tokens=mean(r['output_tokens'] for r in group),
            median_tokens=median(r['output_tokens'] for r in group),
            invalid_fraction=total('invalid')/total('fields') if total('fields') else '',
            reference_matches=total('reference_match') if version=='F0' else '',
            **{k:total(k) for k in ('input_tokens','output_tokens','seconds','limit','fields',
                'invalid','duplicates','malformed','cap_exceeded','strict_hit','parsed_hit',
                'delta_tokens','delta_seconds')}))
    return rows,summary


def run(work,base,tag,versions,factory=GPU):
    data = load_dataset(work/'data')
    refs = json.loads((work/'refs.json').read_text())
    size = len(refs)
    require(size in (20,30),'Unexpected sample size')
    docs = list(data.select(f'controlled_{size}'))
    engine = WOS(data.taxonomy)
    labels = engine.levels[1]
    roots = [engine.names[engine.parent(k)] for k in engine.leaves]
    require(len(labels)==134 and len(docs)==size,'Wrong sample')
    jobs = [(i,v) for i in range(size) for v in VERSIONS]
    random.Random(42).shuffle(jobs)
    folder = base/(f'flatten{size}-'+tag)
    folder.mkdir(exist_ok=True,parents=True)
    meta = folder/'run.json'
    config = dict(tag=tag,model=MODEL,revision=REVISION,max_new_tokens=BUDGET,
                  temperature=.5,greedy='F6',shuffle=42,**versions)
    if meta.exists():
        require(json.loads(meta.read_text())==config,'Restore same GPU and versions')
    save(meta,config)
    legacy_tag = '2fb4a624b775'
    legacy = base/('flatten20-'+legacy_tag)
    reuse = (size==30 and (legacy/'run.json').exists()
             and json.loads((legacy/'run.json').read_text())==dict(config,tag=legacy_tag))
    reused = 0
    print('WOS20 checkpoint compatibility:',reuse,flush=True)
    records = {}
    gpu = None
    for j,(i,v) in enumerate(jobs,1):
        ref = refs[i]
        doc = docs[i].features
        require(doc.id==ref['id'],'Misaligned reference')
        msg = messages(v,labels,roots,doc.text)
        path = folder/f"{ref['index']:03}_{v}.json"
        signature = dict(version=v,uid=doc.id,seed=ref['seed'],prompt_hash=digest(json.dumps(msg)))
        source = legacy/path.name
        if path.exists():
            record = json.loads(path.read_text())
        elif reuse and i<20 and source.exists():
            record = json.loads(source.read_text())
            require(all(record[k]==val for k,val in signature.items()),'Legacy checkpoint mismatch')
            save(path,record)
            reused += 1
        else:
            if gpu is None:
                gpu = factory()
            record = dict(**signature,**gpu.generate(v,msg,labels,ref['seed']))
            save(path,record)
        require(all(record[k]==val for k,val in signature.items()),'Checkpoint mismatch')
        if v=='F0':
            require(record['input_tokens']==ref['input_tokens'],'Baseline token mismatch')
        records[i,v] = record
        print(j,'/',len(jobs),v,ref['index'],record['output_tokens'],'tokens',
              round(record['seconds'],2),'s',flush=True)
    print('Imported WOS20 calls:',reused,flush=True)
    rows,summary = analyze(records,docs,refs,engine)
    table(folder/'calls.csv',rows)
    table(folder/'summary.csv',summary)
    archive = folder.with_suffix('.zip')
    with ZipFile(archive.with_suffix('.tmp'),'w',compression=ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p.suffix in ('.json','.csv'):
                z.write(p,p.name)
    archive.with_suffix('.tmp').replace(archive)
    print(archive,flush=True)
    return summary


if __name__=='__main__':
    import torch
    import transformers
    run(Path.cwd(),Path(sys.argv[1]),sys.argv[2],dict(gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),transformers=transformers.__version__))
