from __future__ import annotations
import json, math
from pathlib import Path
import torch
from ..knowledge.tokenizer import Tokenizer

@torch.no_grad()
def perplexity(model,data,device="cpu",max_batches=20):
    model.eval(); total=n=0
    for i,(x,y) in enumerate(data):
        if i>=max_batches: break
        _,loss=model(x.to(device),y.to(device),include_auxiliary_loss=False); total+=float(loss); n+=1
    return math.exp(total/max(n,1)) if n else float("inf")

def benchmark(model,tokenizer,device="cpu")->dict:
    model.eval(); prompts=["o céu é", "a casa é", "cérebro artificial"]
    samples=[]
    for p in prompts:
        ids=tokenizer.encode(p); gen=model.generate(ids,max_new=12,temperature=0.7,top_k=10,top_p=0.9); samples.append(tokenizer.decode(gen))
    return {"samples":samples,"parameter_count":model.parameter_count(),"layers":model.config.n_layers,"d_model":model.config.d_model}

def save_report(path:Path,metrics:dict): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
