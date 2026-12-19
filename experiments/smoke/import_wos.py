"""Check the shared WOS smoke run against the original pilot, then store it locally."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

from htc.datasets import load_dataset, require
from htc.methods.hieps import HiEPS, STRATEGIES
from htc.methods.hieps.runtime import MODEL, REVISION, digest


def verify(path):
    dataset = load_dataset('data/processed/wos')
    model = HiEPS(dataset.taxonomy,'wos')
    reported = json.loads(Path('experiments/smoke/wos_colab.json').read_text())
    calls = []
    with ZipFile(path) as z, ZipFile('results/wos100_qwen14b_results.zip') as old:
        require(len(set(z.namelist()))==len(z.namelist()),'Duplicate members')
        meta = json.loads(z.read('run.json'))
        require((meta['dataset'],meta['split'],meta['model'],meta['revision'])==
                ('wos','smoke_10',MODEL,REVISION),'Unexpected run configuration')
        require(json.loads(z.read('summary.json'))==reported,'Unexpected summary')
        rows = map(json.loads,z.read('predictions.jsonl').splitlines())
        for i,(doc,row) in enumerate(zip(dataset.select('smoke_10'),rows,strict=True)):
            uid = doc.features.id
            require(row['document_id']==uid,'Document order mismatch')
            records = {k:json.loads(old.read(f'{i:03}_{k}.json')) for k in STRATEGIES}
            used = []
            def backend(key,strategy,text):
                ref = records[strategy]
                require(ref['id']==key==uid,'Pilot ID mismatch')
                def ask(prompt):
                    j = ask.index
                    call = json.loads(z.read(f'{digest(uid)}/{strategy}_{j}.json'))
                    require((call['id'],call['strategy'],call['index'])==(uid,strategy,j),'Call mismatch')
                    require(call['prompt_sha256']==digest(prompt) and call['text_sha256']==digest(text),
                            'Input mismatch')
                    for field in ('seed','raw','input_tokens','output_tokens','limit'):
                        require(call[field]==ref['calls'][j][field],f'{uid} {strategy} {j} {field}')
                    used.append(call)
                    ask.index += 1
                    return call['raw']
                ask.index = 0
                return ask
            result = json.loads(json.dumps(model.predict(doc.features,backend)))
            require(all(row[k]==v for k,v in result.items()),'Prediction mismatch')
            require(len(used)==sum(len(r['calls']) for r in records.values()),'Call count mismatch')
            calls.extend(used)
        require(len(calls)==reported['calls'],'Total call count mismatch')
        for key in ('seconds','limit','input_tokens','output_tokens'):
            require(math.isclose(sum(c[key] for c in calls),reported[key]),key)
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    src = parser.parse_args().archive
    checksum = verify(src)
    dest = Path('results/wos-smoke_10-781489105bf9.zip')
    if not dest.exists():
        shutil.copyfile(src,dest)
    require(hashlib.sha256(dest.read_bytes()).hexdigest()==checksum,'Archive conflict')
    print('Verified and stored',dest,checksum)
