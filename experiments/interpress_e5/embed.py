"""Encode title and lead with a pinned multilingual E5 revision."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel

REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
MODEL = 'intfloat/multilingual-e5-small'

def encode(folder, local=None):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if not local or local == 'hub':
        from huggingface_hub import snapshot_download
        local = snapshot_download(MODEL,revision=REVISION,allow_patterns=['model.safetensors','config.json','tokenizer.json'])
    tok = Tokenizer.from_file(str(Path(local)/'tokenizer.json'))
    tok.enable_truncation(max_length=int(sys.argv[3]) if len(sys.argv)>3 else 256)
    rows = [json.loads(line) for line in (folder/'sample.jsonl').read_text().splitlines()]
    assert len(set(r['id'] for r in rows)) == len(rows) == 8500
    assert all(r['code']==i//500 for i,r in enumerate(rows))
    seq = [x.ids for x in tok.encode_batch(['query: '+r['text'] for r in rows])]
    assert seq[0][0]==0 and seq[0][-1]==2
    lengths = np.array(list(map(len,seq)))
    print(device, lengths.mean(), (lengths==256).sum(),flush=True)
    mdl = AutoModel.from_pretrained(local, local_files_only=True, dtype=torch.float32 if device=='cpu' else torch.float16).to(device).eval()
    result = np.empty((len(seq),384),dtype=np.float32)
    start=time.time()
    with torch.inference_mode():
        for b in range(0,len(seq),32):
            idx=np.argsort(lengths)[b:b+32]
            width=int((lengths[idx].max()+31)//32*32)
            ids=torch.tensor([seq[i]+[1]*(width-len(seq[i])) for i in idx],device=device)
            mask=(ids!=1).long()
            h=mdl(input_ids=ids,attention_mask=mask).last_hidden_state.float()
            pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            result[idx]=torch.nn.functional.normalize(pooled,dim=1).cpu().numpy()
            if b%640==0: print(b,round(time.time()-start,1),flush=True)
    assert np.allclose(np.linalg.norm(result,axis=1),1,atol=1e-4)
    np.save(folder/'vectors.npy',result)
    print('Done',time.time()-start)

if __name__=='__main__':
    encode(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
