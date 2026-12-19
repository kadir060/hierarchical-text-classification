import json,tempfile,zipfile,csv,math
from pathlib import Path
book=json.loads(Path('results/WOS_holdout_100.ipynb').read_text())
def cell(i):return ''.join(book['cells'][i]['source'])
exec(cell(5))
exec(cell(6))
exec(cell(12).split('for row in compare')[0])
with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile('results/wos100_qwen14b_results.zip') as z:
    original=list(map(json.loads,z.read('documents.jsonl').splitlines()))
    assert not {d['id'] for d in original}&{d['id'] for d in docs}
    for name in z.namelist():
        if name[:3].isdigit() and '/' not in name:Path(tmp,name).write_bytes(z.read(name))
    ref={int(r['mask']):r for r in csv.DictReader(open('experiments/wos100/pvv.csv'))}
    for row in compare(original,Path(tmp)):
        print(row['mask'],row['micro'])
        assert all(math.isclose(float(ref[row['mask']][k]),v) for k,v in row.items())
