"""Reconstruct and audit the frozen prompt comparison without GPU inference."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

from experiments.prompt import build, runner
from htc.datasets import require

HERE = Path(__file__).parent
TAG = 'f25e3f085990'
SHA = '5033cc6ca9ad2f2f3f46cd50a8ddf43fe4851dca4026f1d5d7dde65334e6794d'


def read_csv(blob):
    return list(csv.DictReader(io.StringIO(blob.decode())))


def write(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(archive):
    require(hashlib.sha256(archive.read_bytes()).hexdigest()==SHA,'Wrong archive')
    sample = build.sample()
    manifest = read_csv((HERE/'manifest.csv').read_bytes())
    for r,m in zip(sample,manifest,strict=True):
        require(all(str(r[k])==val for k,val in m.items()),'Changed sample')
    lookup = {r['key']:r for r in sample}
    records = []
    with ZipFile(archive) as z:
        root = 'prompts-'+TAG+'/'
        expected = {root+k+'-'+v+'.json' for k in lookup for v in runner.VERSIONS}
        expected.update(root+k for k in ['run.json','calls.csv','summary.csv'])
        require(set(z.namelist())==expected and len(z.namelist())==363 and not z.testzip(),'Archive members')
        config = json.loads(z.read(root+'run.json'))
        require((config['batch'],config['model'],config['revision'],config['temperature'])==
                (TAG,build.MODEL,build.REVISION,.5),'Model mismatch')
        seen = set()
        for stored in read_csv(z.read(root+'calls.csv')):
            key,v = stored['key'],stored['version']
            r = lookup[key]
            require((key,v) not in seen and v in runner.VERSIONS,'Duplicate or wrong version')
            seen.add((key,v))
            obj = json.loads(z.read(root+key+'-'+v+'.json'))
            raw = obj.pop('raw')
            tr = r['dataset'] in ('interpress','dergipark_tr')
            multi = r['strategy'].endswith('_all')
            args = runner.messages(r['prompt'],r['text'],tr,multi,v)
            require((obj['key'],obj['version'],obj['seed'],obj['message_hash'])==
                    (key,v,r['seed'],build.digest(json.dumps(args))),'Message mismatch')
            cap = 64 if v in ('V3','V4') else 1000
            require(0<obj['output_tokens']<=cap and obj['input_tokens']>0 and
                    obj['limit']==int(obj['output_tokens']==cap) and
                    math.isfinite(obj['seconds']) and obj['seconds']>0,'Cost mismatch')
            if v=='V0':
                require(build.digest(raw)==r['old_hash'],'V0 mismatch')
            row = dict(dataset=r['dataset'],strategy=r['strategy'],size=r['size'],
                       reference_matches=int(v=='V0'),**obj,**runner.grade(r,v,raw))
            require({k:str(x) for k,x in row.items()}==stored,'Archived metrics mismatch')
            codes = list(dict.fromkeys(x for x in re.findall(r'\b[NP]\d+\b',raw.upper()) if x in r['codes']))
            row.update(doc=r['doc'],language='TR' if tr else 'EN',mode='all' if multi else 'single',
                       options='1-50' if r['size']<=50 else '51-200' if r['size']<=200 else '201+',
                       non_target_selection=int(not r['positive'] and row['selected']>0),
                       target_rank=codes.index(r['target'])+1 if row['hit'] else 0)
            records.append(row)
        require(len(seen)==360,'Incomplete archive')
        with tempfile.TemporaryDirectory() as tmp:
            runner.report(Path(tmp),records)
            actual = read_csv((Path(tmp)/'summary.csv').read_bytes())
            require(actual==read_csv(z.read(root+'summary.csv')),'Summary mismatch')
            require(actual[:5]==read_csv((HERE/'colab_summary.csv').read_bytes()),'Log mismatch')
    return records


def stats(group,value,v,rows):
    def total(k):
        return sum(r[k] for r in rows)
    n = len(rows)
    return dict(group=group,value=value,version=v,n=n,pos=total('positive'),neg=n-total('positive'),
                **{k:total(k) for k in ('hit','top1','strict','strict_success','false_none',
                       'correct_none','non_target_selection','no_accepted','invalid_code',
                       'selected','limit','seconds','input_tokens','output_tokens')})


def main(src):
    records = audit(src)
    grouped = []
    pairs = {r['key']:{} for r in records}
    for r in records:
        pairs[r['key']][r['version']] = r
    for field in ['dataset','language','strategy','options','mode','overall']:
        for val in sorted({r.get(field,'all') for r in records}):
            for v in runner.VERSIONS:
                rows = [r for r in records if r.get(field,'all')==val and r['version']==v]
                grouped.append(stats(field,val,v,rows))
    diff = []
    for key,versions in sorted(pairs.items()):
        a,b = versions['V3'],versions['V4']
        require(a['message_hash']==b['message_hash'] and a['input_tokens']==b['input_tokens'],'V3/4 inputs')
        row = {k:a[k] for k in ('key','dataset','doc','strategy','size','positive')}
        for v in ('V3','V4'):
            for k in ('hit','top1','target_rank','selected','strict','correct_none','false_none',
                      'no_accepted','strict_success','seconds'):
                row[v+'_'+k] = versions[v][k]
        diff.append(row)
    docrows = []
    for name,i in sorted({(r['dataset'],r['doc']) for r in records}):
        rows = [r for r in records if r['dataset']==name and r['doc']==i]
        for v in ('V3','V4'):
            docrows.append(stats(name,i,v,[r for r in rows if r['version']==v]))
    dest = Path('results')/f'prompts-{TAG}.zip'
    if not dest.exists():
        shutil.copyfile(src,dest)
    require(hashlib.sha256(dest.read_bytes()).hexdigest()==SHA,'Archive conflict')
    out = HERE/'analysis'
    out.mkdir(exist_ok=True)
    write(out/'groups.csv',grouped)
    write(out/'paired.csv',diff)
    write(out/'documents.csv',docrows)
    write(out/'decisions.csv',[{k:r[k] for k in ('key','version','positive','strict','hit','top1',
          'false_none','correct_none','no_accepted','non_target_selection','selected','target_rank',
          'invalid_code','seconds','output_tokens')} for r in records])
    print('Verified 360 outputs, 30 summaries, 72 baseline matches,',len(docrows)//2,'document views')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('src',type=Path)
    main(cli.parse_args().src)
