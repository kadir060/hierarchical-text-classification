"""Audit the six-dataset smoke archive without extracting untrusted paths."""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from htc.datasets import load_dataset, require
from htc.evaluation import scores
from htc.methods.hieps import HiEPS, STRATEGIES
from htc.methods.hieps.runtime import MODEL, REVISION, digest
from notebooks.smoke_batch import NAMES, summarize


def read(z,key):
    return json.loads(z.read(key))


def check_call(c,uid,key,index,prompt,text):
    require((c['id'],c['strategy'],c['index'])==(uid,key,index),'Call identity mismatch')
    require(c['seed']==int(digest(f'42:{uid}:{key}:{index}')[:8],16),'Seed mismatch')
    require((c['prompt_sha256'],c['text_sha256'])==(digest(prompt),digest(text)),'Input mismatch')
    require(math.isfinite(c['seconds']) and c['seconds']>=0 and c['input_tokens']>0
            and 0<c['output_tokens']<=1000 and c['limit']==(c['output_tokens']==1000),'Bad cost')


def audit(z,root,name,reference):
    folder = Path('data/processed')/name
    data = load_dataset(folder)
    model = HiEPS(data.taxonomy,name)
    prefix = root+name+'/'
    meta = read(z,prefix+'run.json')
    require((meta['model'],meta['revision'],meta['dataset'],meta['split'])==
            (MODEL,REVISION,name,'smoke_10'),'Run identity mismatch')
    require(meta['taxonomy']==digest((folder/'taxonomy.json').read_text())
            and meta['ids']==digest(json.dumps(data.splits['smoke_10'])),'Taxonomy or split mismatch')
    rows = list(map(json.loads,z.read(prefix+'predictions.jsonl').splitlines()))
    docs = list(data.select('smoke_10'))
    totals = {k:Counter() for k in STRATEGIES}
    detail = []
    truth = []
    for i,(doc,r) in enumerate(zip(docs,rows,strict=True)):
        uid = doc.features.id
        sub = prefix+digest(uid)+'/'
        require(read(z,sub+'prediction.json')==r,'Per-document checkpoint mismatch')
        gold = doc.paths[0]
        truth.append(gold)
        stats = Counter()
        def backend(uid,k,text):
            j = 0
            ref = read(reference,f'{i:03}_{k}.json') if name=='wos' else None
            def current():
                return read(z,sub+f'{k}_{j}.json')
            def ask(prompt):
                nonlocal j
                c = current()
                check_call(c,uid,k,j,prompt,text)
                if ref:
                    require(ref['id']==uid and ref['calls'][j]['raw']==c['raw'],'WOS reference mismatch')
                usage = dict(calls=1,**{f:c[f] for f in ('seconds','input_tokens','output_tokens','limit')})
                stats.update(usage)
                t = totals[k]
                t.update(usage)
                if name!='wos':
                    codes = set(re.findall(r'\b[NP]\d+\b',c['raw'].upper()))
                    offered = set(re.findall(r'(?m)^ *(?:L\d+ )?([NP]\d+) ',prompt))
                    answer = c['raw'].strip().upper()
                    t['no_code'] += not codes
                    t['none'] += answer=='NONE'
                    t['none_mentioned'] += bool(re.search(r'\bNONE\b',answer))
                    pattern = r'[PN]\d+' + (r'(?:\s*\|\|\s*[PN]\d+)*' if k.endswith('_all') else '')
                    t['strict_format'] += answer=='NONE' or bool(re.fullmatch(pattern,answer) and codes <= offered)
                    t['out_of_menu'] += bool(codes-offered)
                    t['no_accepted'] += not codes.intersection(offered)
                    t['no_code_seconds'] += c['seconds'] if not codes else 0
                    t['long'] += c['output_tokens']>=100
                    t['long_seconds'] += c['seconds'] if c['output_tokens']>=100 else 0
                    if k in ('path_single','flatten_single','bfs_single','dfs_single','path_all','flatten_all'):
                        target = 'N'+str(gold[-1]) if k.startswith('flatten') else model.engine.codes[gold]
                        if target in offered:
                            t['target_shown'] += 1
                            t['target_mentioned'] += target in codes
                j += 1
                return c['raw']
            # Match the next logged prompt to reconstruct original menu splits.
            ask.fits = lambda prompt:current()['prompt_sha256']==digest(prompt)
            return ask
        got = json.loads(json.dumps(model.predict(doc.features,backend)))
        require(all(r[k]==v for k,v in got.items()),f'Replay mismatch {name} {i}')
        require(all(math.isclose(stats[k],v) for k,v in r['cost'].items()),'Cost mismatch')
        proposed = [tuple(p) for s in r['strategies'].values() for p in s['output']['paths']] if name!='wos' else []
        pred = tuple(r['path_valid'])
        detail.append(dict(dataset=name,index=i,depth=len(gold),root_hit=bool(pred and pred[0]==gold[0]),
                           gold_proposed=gold in proposed if name!='wos' else '',
                           gold_root_proposed=any(p[0]==gold[0] for p in proposed) if name!='wos' else '',
                           exact=pred==gold,nonempty=sum(any(x!=-1 for layer in s['layers'] for x in layer)
                           for s in r['strategies'].values()),pred_depth=sum(x!=-1 for x in pred),**stats))
    summary = summarize(rows,docs)
    stored = read(z,prefix+'summary.json')
    require(summary=={k:stored[k] for k in summary}==read(z,root+'batch.json')['results'][name],name)
    require(summary['calls']==sum(bool(re.search(r'_[0-9]+\.json$',f)) for f in z.namelist()
                                if f.startswith(prefix)),'Extra or missing calls')
    ensemble = []
    for method in ('majority','path_valid'):
        pairs = [(d.paths,[r[method]] if r[method] else []) for d,r in zip(docs,rows)]
        metrics = scores(pairs,data.taxonomy)
        require(metrics['micro_f1']==summary[method]['micro_f1'] and metrics['exact']==summary[method]['exact'],method)
        ensemble.append(dict(dataset=name,method=method,**metrics,**{k:summary[k] for k in
                        ('calls','seconds','input_tokens','output_tokens','limit')}))
    strategies = []
    for k,t in totals.items():
        layers = [r['strategies'][k]['layers'] for r in rows]
        pairs = [([g],[[x for l in ls for x in l]]) for g,ls in zip(truth,layers)]
        m = scores(pairs,data.taxonomy)
        hits = sum(all(x in ls[l] for l,x in enumerate(g)) for g,ls in zip(truth,layers))
        diag = ('no_code','none','none_mentioned','strict_format','out_of_menu','no_accepted','no_code_seconds','long','long_seconds',
                'target_shown','target_mentioned')
        strategies.append(dict(dataset=name,strategy=k,micro_f1=m['micro_f1'],precision=m['precision'],
                               recall=m['recall'],empty=m['abstained'],all_gold_levels=hits,
                               **{f:t[f] for f in ('calls','seconds','input_tokens','output_tokens','limit')},
                               **{f:t[f] if name!='wos' and not (k.startswith('parent') and f.startswith('target_'))
                                  else '' for f in diag}))
    return ensemble,strategies,detail,list(zip(data.splits["smoke_10"],truth))


def main(src,out):
    tables = {k:[] for k in ('ensemble','strategies','diagnostics')}
    with ZipFile(src) as z, ZipFile('results/wos100_qwen14b_results.zip') as ref:
        require(len(z.namelist())==len(set(z.namelist())) and not z.testzip(),'Bad archive')
        root, = [p[:-10] for p in z.namelist() if p.split('/')[-1]=='batch.json']
        require(not read(z,root+'batch.json')['errors'],'Partial batch')
        for name in NAMES:
            a,b,c,gold = audit(z,root,name,ref)
            if name=='dbpedia':
                tag = read(z,root+'dbpedia/run.json')['package']
                require(re.fullmatch('[a-f0-9]{12}',tag),'Invalid batch tag')
            elif name!='wos':
                require(read(z,root+name+'/run.json')['package']==tag,'Mixed package')
            if name=='dergipark_tr':
                paired = gold
            if name=='dergipark_en':
                require(gold==paired,'Paired paths mismatch')
            for dest,rows in zip(tables.values(),(a,b,c)):
                dest.extend(rows)
            print(name,a[-1],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        with (out/(name+'.csv')).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    dest = Path('results')/f'smoke-six-{tag}.zip'
    if not dest.exists():
        shutil.copyfile(src,dest)
    require(dest.read_bytes()==src.read_bytes(),'Archive conflict')
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('--out',type=Path,default=Path('experiments/smoke/six'))
    main(**vars(parser.parse_args()))
