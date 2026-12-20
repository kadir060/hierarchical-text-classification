"""Freeze paired, text-disjoint evaluation cohorts from the local releases."""
import hashlib
import json
import random
from build_colab import ROOT

NAMES = ('wos','dbpedia','amazon','interpress','dergipark_tr','dergipark_en')
DATA = ROOT/'data/processed'
LOCK = ROOT/'experiments/prompt/cohorts.json'


def manifest(name, split):
    return json.loads((DATA/name/'splits'/f'{split}.json').read_text())['document_ids']


def freeze():
    result = {}
    for name in NAMES:
        if name == 'dergipark_en':
            continue
        group = [name,'dergipark_en'] if name == 'dergipark_tr' else [name]
        pilot = manifest(name,'pilot_100')
        test = manifest(name,'test')
        seen, hashes = set(), {}
        for lang in group:
            if (manifest(lang,'pilot_100') != pilot or manifest(lang,'smoke_10') != pilot[:10]
                    or manifest(lang,'test') != test or len(set(pilot)) != 100):
                raise ValueError(f'Split drift in {lang}')
            wanted = set(test).union(pilot)
            with (DATA/lang/'documents.jsonl').open() as stream:
                for row in map(json.loads,stream):
                    uid = row['id']
                    if uid in wanted:
                        normalized = ' '.join(row['text'].casefold().split())
                        hashes.setdefault(uid,set()).add(hashlib.sha256(normalized.encode()).hexdigest())
            seen.update(h for uid in pilot for h in hashes[uid])
        if name == 'wos':
            pool = json.loads((ROOT/'experiments/wos100/holdout_ids.json').read_text())
            if not set(pool).issubset(test):
                raise ValueError('WOS holdout drift')
        else:
            pool = random.Random(43).sample(test,len(test))
        holdout = []
        for uid in pool:
            if uid not in pilot and seen.isdisjoint(hashes[uid]):
                holdout.append(uid)
                seen.update(hashes[uid])
                if len(holdout)==100:
                    break
        if len(set(holdout)) != 100:
            raise ValueError(name)
        for lang in group:
            result[lang] = dict(pilot_100=pilot,holdout_100=holdout)
    if LOCK.exists() and json.loads(LOCK.read_text()) != result:
        raise ValueError('Frozen cohorts changed')
    LOCK.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    freeze()
