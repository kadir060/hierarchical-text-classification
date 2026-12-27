"""Run as a subprocess inside the original, unpacked V4 notebook work directory."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import compare as c

TAG = '262ca8712281-holdout_100-V4'
UID = 'interpress:303595006'
SHA = '4338a26263a1f4764a5dc27d50c38d1cfa7dedbba5e6a6d97c4a2779b7a25391'


def recover(base, versions, factory):
    name = 'compare-' + TAG
    source = base / (name + '-partial.zip')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA, 'Wrong partial ZIP'
    dest = base / 'interpress-recovery-v1'
    root = dest / name
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as z:
        meta = json.loads(z.read('run.json'))
        assert all(meta[k] == v for k, v in versions.items()), 'Restore matching environment'
        assert meta['tag'] == TAG and meta['context'] == c.CONTEXT == 8192
        pairs = {}
        for dataset in c.NAMES:
            if dataset != 'interpress':
                (root / dataset).mkdir(exist_ok=True)
                rows = json.loads(z.read(dataset + '/predictions.json'))
                assert len(rows) == 100
                for row in rows:
                    pairs[dataset, row['V4']['document_id']] = row
        assert len(pairs) == 500
        ids = [d.features.id for d in c.load_dataset('interpress').select('holdout_100')]
        assert len(ids) == 100 and ids[23] == UID
        previous = set(map(c.digest, ids[:23]))
        calls = [n for n in z.namelist() if n.startswith('interpress/')]
        assert len(calls) == 230
        for n in calls:
            _, folder, filename = n.split('/')
            assert folder in previous and filename.endswith('.json')
            p = root / n
            p.parent.mkdir(exist_ok=True, parents=True)
            if p.exists():
                assert p.read_bytes() == z.read(n)
            else:
                c.save(p, json.loads(z.read(n)))
    original = c.compare_document

    def resume(model, item, folder, gpu, first, arms):
        dataset = folder.parent.name
        if dataset != 'interpress':
            pair = pairs[dataset, item.id]
            return pair, pair['V4']['cost']
        if item.id != UID:
            return original(model, item, folder, gpu, first, arms)
        assert gpu.backend.model.config.max_position_embeddings >= 32768
        c.save(root/'context_override.json', dict(uid=UID, context=32768, source_sha256=SHA))
        print('Interpress 24: context 32768, full document', flush=True)
        c.CONTEXT = 32768
        try:
            return original(model, item, folder, gpu, first, arms)
        finally:
            c.CONTEXT = 8192

    c.compare_document = resume
    try:
        c.run(dest, TAG, versions, factory, split='holdout_100', arms=('V4',))
    finally:
        c.compare_document = original
    final = base / (name + '-recovered.zip')
    tmp = final.with_suffix('.tmp')
    with ZipFile(source) as old, ZipFile(dest/(name+'.zip')) as new, ZipFile(tmp,'w',ZIP_DEFLATED) as out:
        assert json.loads(new.read('errors.json')) == {}
        for n in old.namelist():
            if n not in new.NameToInfo:
                out.writestr(n, old.read(n))
        for n in new.namelist():
            if n in old.NameToInfo and n not in ('errors.json','summary.csv','unique_cost.csv'):
                assert json.loads(new.read(n)) == json.loads(old.read(n)), n
            out.writestr(n, new.read(n))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for dataset in c.NAMES:
            rows = json.loads(z.read(dataset+'/predictions.json'))
            assert len(rows)==100 and all(len(r['V4']['strategies'])==8 for r in rows)
    tmp.replace(final)
    print('600 documents, 4800 outputs. Download:', final)


if __name__ == '__main__':
    import torch
    import transformers
    recover(Path(sys.argv[1]), dict(gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__), transformers=transformers.__version__), c.GPU)
