"""Verify pilot input fingerprint, raw responses, labels, costs and votes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from htc.datasets import load_dataset, require
from . import HiEPS, STRATEGIES

# Generated independently using predict() from the pilot notebook, in STRATEGIES order.
DIGEST = 'd3b042fc99ee990c9c9cab6477b9362862de2e0465bf47006f0db2bb5e080a53'


def verify(folder,archive):
    data = load_dataset(folder)
    model = HiEPS(data.taxonomy,'wos')
    ids = {node.name:i for i,node in data.nodes.items()}
    digest = hashlib.sha256()
    calls = []
    scores = {mode:[0,0,0] for mode in ('majority','path_valid')}
    with ZipFile(archive) as z:
        docs = list(map(json.loads,z.read('documents.jsonl').splitlines()))
        rows = list(csv.DictReader(io.StringIO(z.read('predictions.csv').decode())))
        expected = {(int(r['index']),r['method']):r for r in rows}
        require(len(rows)==len(expected)==1000 and len(docs)==100,'Pilot size mismatch')
        for i,(row,doc) in enumerate(zip(data.select('pilot_100'),docs,strict=True)):
            require(row.features.id==doc['id'] and row.features.text==doc['text']
                    and list(row.paths[0])==doc['paths'][0],'Pilot alignment')
            records = {k:json.loads(z.read(f'{i:03}_{k}.json')) for k in STRATEGIES}
            def backend(uid,key,text):
                r = records[key]
                require((r['id'],r['strategy'])==(uid,key),'Archive alignment')
                def ask(prompt):
                    digest.update(json.dumps([prompt,text]).encode())
                    call = r['calls'][len(ask.used)]
                    ask.used.append(call)
                    calls.append(call)
                    return call['raw']
                ask.used = []
                r['used'] = ask.used
                return ask
            result = model.predict(row.features,backend)
            for key,r in records.items():
                require(r['used']==r['calls'] and result['strategies'][key]['output']==r['output'],
                        f'Generation mismatch {i} {key}')
            for key in (*STRATEGIES,*scores):
                target = expected[i,key]
                layers = [[ids.get(x,-1) for x in target[f'pred_L{l}'].split('|')] for l in (1,2)]
                if key in scores:
                    path = result[key]
                    actual = [[x] for x in path]
                    scores[key][0] += len(set(path)&set(row.paths[0]))
                    scores[key][1] += int(path==row.paths[0])
                    scores[key][2] += int(data.taxonomy.is_valid_path(path))
                else:
                    actual = result['strategies'][key]['layers']
                require(actual==layers,f'Prediction mismatch {i} {key} {actual} {layers}')
    require(len(calls)==998 and digest.hexdigest()==DIGEST,'Prompt or call mismatch')
    print('100 documents, 998 calls, 800 strategy outputs, 200 ensemble decisions matched')
    print('Correct labels / 200, exact / 100, valid / 100:',scores)
    print({k:sum(c[k] for c in calls) for k in ('input_tokens','output_tokens','seconds','limit')})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=Path('results/wos100_qwen14b_results.zip'))
    parser.add_argument('--folder',type=Path,default=Path('data/processed/wos'))
    verify(**vars(parser.parse_args()))
