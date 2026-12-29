"""Read-only results, local document replay and optional CUDA inference."""
import ast
import base64
import csv
import hashlib
import io
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from experiments.prompt.compare import GPU, NAMES
from htc.app.live import evaluate, infer
from htc.app.engine import read_taxonomy

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/'experiments'
PILOT = EXP/'pilot'
ARCHIVE = ROOT/'results/compare-262ca8712281-holdout_100-V4-recovered.zip'
BOOK = ROOT/'results/HiEPS_holdout_100.ipynb'
LOCK = threading.Lock()


def table(file):
    with file.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=6)
def replay_data(name):
    with ZipFile(ARCHIVE) as z:
        pairs = json.loads(z.read(name+'/predictions.json'))
    src = ''.join(json.loads(BOOK.read_text())['cells'][3]['source'])
    payload = base64.b64decode(ast.literal_eval(ast.parse(src).body[-1].value.args[0]))
    if hashlib.sha256(payload).hexdigest()[:12]!='262ca8712281':
        raise HTTPException(409,'Unexpected holdout notebook')
    with ZipFile(io.BytesIO(payload)) as pack:
        docs = {d['id']:d for d in map(json.loads,pack.read(name+'/documents.jsonl').splitlines())}
    return [(docs[p['V4']['document_id']],p['V4']) for p in pairs]


class Query(BaseModel):
    policy: str = "all"
    text: str = Field(min_length=20,max_length=40000)


@lru_cache(maxsize=1)
def gpu():
    return GPU()


def research(data, public=False, *, allow_cuda=True):
    router = APIRouter(prefix='/api/research')
    live = allow_cuda and os.environ.get('HIEPS_LIVE')=='1'

    def taxonomy(name):
        if name not in NAMES:
            raise HTTPException(404,'Unknown dataset')
        file = data/name/'taxonomy.json'
        if not file.is_file():
            raise HTTPException(404,'Prepare the local dataset first.')
        return read_taxonomy(file)

    @router.get('')
    def overview():
        return dict(scores=table(EXP/'holdout/comparison.csv'),exits=table(EXP/'holdout/exits.csv'),
                    contrasts=table(EXP/'holdout/contrasts.csv'),hgclr=table(EXP/'hgclr/results.csv'),
                    replay=not public and ARCHIVE.is_file() and BOOK.is_file(),live=live,public=public)

    @router.get('/tree/{name}')
    def tree(name: str):
        return [dict(id=k,name=n.name,parents=n.parents) for k,n in taxonomy(name).nodes.items()]

    @router.get('/example/{name}/{index}')
    def example(name: str,index: int):
        tree = taxonomy(name)
        if public or not 1<=index<=100 or not ARCHIVE.is_file() or not BOOK.is_file():
            raise HTTPException(404,'Local holdout example unavailable.')
        d,row = replay_data(name)[index-1]
        return dict(text=d['text'],uid=d['id'],gold=[tree.nodes[i].name for i in d['paths'][0]],
                    **evaluate(name,tree,row,d['paths'][0]))

    @router.post('/live/{name}')
    def classify(name: str, item: Query):
        if not live:
            raise HTTPException(503,'CUDA inference is disabled.')
        tree = taxonomy(name)
        with LOCK:
            try:
                return infer(name, tree, item.text, item.policy, gpu())
            except ValueError as exc:
                raise HTTPException(422,str(exc)) from exc
    return router
