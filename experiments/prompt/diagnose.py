"""Replay recorded menu boundaries and trace target coverage in the paired smoke study."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.prompt.audit import ROOT, audit, inputs, subsets
from experiments.prompt.compare import ARMS, NAMES, STRATEGIES, decode, digest, messages
from htc.datasets import load_dataset, require
from htc.methods.hieps import HiEPS
from htc.evaluation import scores

TAG = 'compare-8aff624bf8ac'
OLD = 'smoke-six-5dd0d5108b28'
OUT = Path(__file__).parent/'comparison'


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as file:
        w = csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def trace(model,doc,row,read):
    gold, = doc.paths
    engine = model.engine
    stats = {k:Counter() for k in STRATEGIES}
    calls = iter(row['call_ids'])
    current = next(calls,None)
    record = read(current)
    def backend(uid,key,text):
        counts = stats[key]
        multi = key.endswith('_all')
        target = 'N'+str(gold[-1]) if key.startswith('flatten') else engine.codes[gold]
        def signature(prompt):
            msg = messages(prompt,text,doc.features.language=='tr',multi,record['version'])
            return digest(json.dumps(msg))
        def ask(prompt):
            nonlocal current,record
            codes = re.findall(r'(?m)^ *(?:L\d+ )?([PN]\d+) ',prompt)
            require(codes==record['codes'] and signature(prompt)==record['message_hash']
                    and record['strategy']==key,'Unexpected menu')
            raw = record['raw']
            selected,_,none = decode(raw,codes,multi)
            counts['calls'] += 1
            if target in codes:
                if not counts['shown']:
                    counts['first_hit'] = int(target in selected)
                counts['shown'] += 1
                counts['hits'] += int(target in selected)
            elif not key.startswith('parent'):
                counts['negative'] += 1
                counts['negative_none'] += int(none)
            current = next(calls,None)
            record = read(current) if current else None
            return raw
        # Recover the logged splits and replay reduction rounds, without a GPU/tokenizer.
        ask.fits = lambda p: record is not None and signature(p)==record['message_hash']
        return ask
    result = model.predict(doc.features,backend)
    require(current is None and all(json.loads(json.dumps(v))==row[k] for k,v in result.items()),
            'Routing or prediction drift')
    return stats


def main():
    archive = ROOT/'results'/(TAG+'.zip')
    output = ROOT/'results'/TAG
    audit(archive,output)
    OUT.mkdir(exist_ok=True)
    for key in ('summary','strategies','paired','unique_cost'):
        with (output/(key+'.csv')).open() as f:
            write(key,list(csv.DictReader(f)))
    details,stages,changes,controls,overview = [],[],[],[],[]
    with ZipFile(archive) as z, ZipFile(ROOT/'results'/(OLD+'.zip')) as old, TemporaryDirectory() as tmp:
        def read(key):
            return json.loads(z.read(TAG+'/'+key))
        inputs(read('run.json'),tmp,None)
        for name in NAMES:
            data = load_dataset(Path(tmp)/name)
            docs = list(data.select('smoke_10'))
            model = HiEPS(data.taxonomy,'wos_codes' if name=='wos' else name)
            pairs = read(name+'/predictions.json')
            prior = list(map(json.loads,old.read(OLD+'/'+name+'/predictions.jsonl').splitlines()))
            def label(p):
                return ' > '.join(data.nodes[k].name for k in p)
            if name=='dergipark_tr':
                paired = [(d.features.id,d.paths) for d in docs]
            if name=='dergipark_en':
                require(paired==[(d.features.id,d.paths) for d in docs],'Misaligned languages')
            for arm in ARMS:
                rows = [p[arm] for p in pairs]
                baseline = scores([(d.paths,[r['path_valid']] if r['path_valid'] else [])
                                   for d,r in zip(docs,prior)],data.taxonomy)
                with (ROOT/'experiments/smoke/six/ensemble.csv').open() as file:
                    oldscore = next(r for r in csv.DictReader(file)
                                    if r['dataset']==name and r['method']=='path_valid')
                require(float(oldscore['micro_f1'])==baseline['micro_f1'],'Baseline metric drift')
                with (output/'strategies.csv').open() as file:
                    resources = {r['strategy']:dict(calls=int(r['calls']),seconds=float(r['seconds']))
                                 for r in csv.DictReader(file) if r['dataset']==name and r['arm']==arm}
                masks = dict(full=255,singles=93,parents=192,without_parent=63,without_flatten_all=223)
                for policy,metrics in zip(masks,subsets(docs,rows,data.taxonomy,resources,masks.values()),strict=True):
                    controls.append(dict(dataset=name,arm=arm,policy=policy,**metrics))
                start = len(details)
                totals = {k:Counter() for k in STRATEGIES}
                for i,(d,p,b) in enumerate(zip(docs,pairs,prior,strict=True)):
                    require(b['document_id']==d.features.id,'Baseline order')
                    gold = list(d.paths[0])
                    r = p[arm]
                    prefix = name+'/'+digest(d.features.id)+'/'
                    stats = trace(model,d,r,lambda c:read(prefix+c+'.json'))
                    pred = r['path_valid']
                    supports = Counter()
                    for k,s in r['strategies'].items():
                        paths = s['output']['paths']
                        supports[k] = int(gold in paths)
                        totals[k].update(stats[k])
                        totals[k].update(proposed=supports[k],root_proposed=int(gold[0] in s['layers'][0]),
                                         proposals=len(paths))
                    details.append(dict(dataset=name,arm=arm,index=i,gold=label(gold),
                        baseline=label(b['path_valid']),prediction=label(pred),
                        base_exact=int(b['path_valid']==gold),exact=int(pred==gold),
                        root_hit=int(pred[:1]==gold[:1]),prefix2=int(len(gold)>=2 and pred[:2]==gold[:2]),
                        depth=len(gold),offers=sum(supports.values()),calls=r['cost']['calls'],
                        seconds=r['cost']['seconds'],**supports))
                    if arm=='V4':
                        for method,q in [('baseline',b),('V4',r),('Hybrid',p['Hybrid'])]:
                            layers = [s['layers'] for s in q['strategies'].values()]
                            def tally(path):
                                return '/'.join(str(sum(k in levels[j] for levels in layers))
                                                for j,k in enumerate(path))
                            changes.append(dict(dataset=name,index=i,method=method,
                                target_votes=tally(gold),winner_votes=tally(q['path_valid']),
                                winner=label(q['path_valid'])))
                group = details[start:]
                require(len(group)==10,'Incomplete group')
                overview.append(dict(dataset=name,arm=arm,baseline_exact=baseline['exact'],
                    root_correct=sum(r['root_hit'] for r in group),
                    prefix2_correct=sum(r['prefix2'] for r in group),
                    depth_at_least_2=sum(r['depth']>=2 for r in group),
                    offered=sum(r['offers']>0 for r in group),
                    offered_but_lost=sum(r['offers']>0 and not r['exact'] for r in group),
                    exact=sum(r['exact'] for r in group),
                    gains=sum(r['exact'] and not r['base_exact'] for r in group),
                    losses=sum(r['base_exact'] and not r['exact'] for r in group),
                    changed_vs_other_arm=sum(p['V4']['path_valid']!=p['Hybrid']['path_valid'] for p in pairs)))
                for k,c in totals.items():
                    stages.append(dict(dataset=name,arm=arm,strategy=k,**{x:c[x] for x in
                        ('calls','shown','first_hit','hits','negative','negative_none',
                         'root_proposed','proposed','proposals')}))
    write('controls',controls)
    write('overview',overview)
    write('paths',details)
    write('routing',stages)
    write('votes',changes)


if __name__=='__main__':
    main()
