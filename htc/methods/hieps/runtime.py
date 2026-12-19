"""Local Transformers backend and resumable per-call logging."""
import hashlib
import json
import time
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-14B-Instruct'
REVISION = 'cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8'


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
    temp.replace(path)


class Transformers:
    def __init__(self, model, revision, device, context, max_new):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if device=='cuda' and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise RuntimeError('Select a BF16-capable CUDA runtime or specify --device cpu')
        self.tok = AutoTokenizer.from_pretrained(model,revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model,revision=revision,dtype=torch.bfloat16 if device=='cuda' else torch.float32,
            device_map={'':device}).eval()
        self.max_new = max_new
        self.context = min(context,self.model.config.max_position_embeddings)

    def encode(self,prompt,text):
        messages = [dict(role='user',content=s) for s in (prompt,text)]
        return self.tok.apply_chat_template(messages,add_generation_prompt=True,
                                            return_tensors='pt',return_dict=False)

    def fits(self,prompt,text):
        return self.encode(prompt,text).shape[1]+self.max_new <= self.context

    def generate(self,prompt,text,seed):
        import torch
        from transformers import set_seed
        ids = self.encode(prompt,text).to(self.model.device)
        n = ids.shape[1]
        if n+self.max_new > self.context:
            raise ValueError('Prompt exceeds context. Text was not truncated.')
        set_seed(seed)
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=True,
                                      temperature=.5,max_new_tokens=self.max_new,
                                      pad_token_id=self.tok.eos_token_id)
        tokens = out[0,n:].tolist()
        raw = self.tok.decode(tokens,skip_special_tokens=True)
        return dict(raw=raw,input_tokens=n,output_tokens=len(tokens),
                    seconds=time.perf_counter()-start,limit=len(tokens)==self.max_new)


class Session:
    def __init__(self,folder,settings,model):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        meta = self.folder/'run.json'
        if meta.exists():
            if json.loads(meta.read_text())!=settings:
                raise ValueError('Run settings changed. Choose another output directory.')
        elif any(self.folder.iterdir()):
            raise ValueError('Output directory has no run manifest')
        else:
            save(meta,settings)
        self.model = model

    def predict(self,classifier,item):
        folder = self.folder/digest(item.id)
        folder.mkdir(exist_ok=True)
        calls = []
        def backend(uid,key,text):
            index = 0
            def ask(prompt):
                nonlocal index
                seed = int(digest(f'42:{uid}:{key}:{index}')[:8],16)
                signature = dict(id=uid,strategy=key,index=index,seed=seed,
                                 prompt_sha256=digest(prompt),text_sha256=digest(text))
                path = folder/f'{key}_{index}.json'
                if path.exists():
                    record = json.loads(path.read_text())
                    if any(record[k]!=v for k,v in signature.items()):
                        raise ValueError(f'Incompatible cached call: {path}')
                else:
                    record = dict(**signature,**self.model.generate(prompt,text,seed))
                    if not record['raw'].strip():
                        raise ValueError(f'Empty model output: {uid} {key} {index}')
                    save(path,record)
                calls.append(record)
                index += 1
                return record['raw']
            ask.fits = lambda prompt:self.model.fits(prompt,text)
            return ask
        result = classifier.predict(item,backend)
        result['cost'] = dict(calls=len(calls),**{
            k:sum(c[k] for c in calls) for k in ('input_tokens','output_tokens','seconds','limit')})
        save(folder/'prediction.json',result)
        return result
