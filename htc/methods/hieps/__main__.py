"""Run all eight HiEPS strategies on one ordered shared split."""
import argparse
import json
from pathlib import Path

from htc.datasets import load_dataset
from . import HiEPS
from .runtime import MODEL, REVISION, Session, Transformers, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',default='pilot_100')
    p.add_argument('--model',default=MODEL)
    p.add_argument('--revision')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--context',type=int,default=32768)
    p.add_argument('--max-new',type=int,default=1000)
    args = p.parse_args()
    data = load_dataset(args.dataset)
    if args.split not in data.splits or not 0 < args.max_new < args.context:
        p.error('Invalid split or generation budget')
    if not args.revision and args.model!=MODEL:
        p.error('Supply --revision for a custom model')
    import torch
    import transformers
    settings = dict(model=args.model,revision=args.revision or REVISION,device=args.device,
                    context=args.context,max_new=args.max_new)
    name = data.metadata['name']
    classifier = HiEPS(data.taxonomy,name)
    manifest = dict(**settings,dataset=name,version=data.metadata['version'],
                    taxonomy=digest((args.dataset/'taxonomy.json').read_text()),
                    split=args.split,ids=digest(json.dumps(data.splits[args.split])),
                    protocol=1,seed=42,temperature=.5,torch=str(torch.__version__),
                    transformers=transformers.__version__)
    session = Session(args.out,manifest,Transformers(**settings))
    temp = args.out/'predictions.jsonl.tmp'
    with temp.open('w',encoding='utf8') as out:
        for i,doc in enumerate(data.select(args.split),1):
            result = session.predict(classifier,doc.features)
            out.write(json.dumps(result,ensure_ascii=False)+'\n')
            print(i,doc.features.id,result['cost'],flush=True)
    temp.replace(args.out/'predictions.jsonl')


if __name__=='__main__':
    main()
