from __future__ import annotations
import math, time
from pathlib import Path
from typing import Iterable
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

class SequenceDataset(Dataset):
    def __init__(self,items,max_length=256): self.items=items; self.max_length=max_length
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        ids=self.items[i][:self.max_length+1]; return torch.tensor(ids[:-1],dtype=torch.long),torch.tensor(ids[1:],dtype=torch.long)
def collate(batch,max_length):
    x=pad_sequence([b[0] for b in batch],batch_first=True,padding_value=0)
    y=pad_sequence([b[1] for b in batch],batch_first=True,padding_value=0)
    return x,y
def sequences(corpus,tokenizer,max_length=256,domains:Iterable[str]|None=None):
    result=[]; allowed=set(domains or [])
    for d in corpus.documents:
        if allowed and d.domain not in allowed: continue
        ids=tokenizer.encode(d.text)
        for i in range(0,len(ids)-1,max_length):
            chunk=ids[i:i+max_length+1]
            if len(chunk)>4: result.append(chunk)
    return result

class Trainer:
    def __init__(self,model,lr=3e-4,device=None,T_max=100000): self.model=model; self.device=device or ("cuda" if torch.cuda.is_available() else "cpu"); model.to(self.device); self.optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=T_max,eta_min=lr*0.01); self.scaler=torch.amp.GradScaler("cuda",enabled=self.device=="cuda"); self.step=0
    def train_epoch(self,data:SequenceDataset,batch_size=16,accumulation=1,max_batches=None):
        loader=DataLoader(data,batch_size=batch_size,shuffle=True,drop_last=True,num_workers=0,collate_fn=lambda b:collate(b,data.max_length)); total=0; count=0; self.model.train()
        for i,(x,y) in enumerate(loader):
            if max_batches and i>=max_batches: break
            x,y=x.to(self.device),y.to(self.device); self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=self.device=="cuda"):
                _,loss=self.model(x,y); loss=loss/accumulation
            self.scaler.scale(loss).backward()
            if (i+1)%accumulation==0: self.scaler.unscale_(self.optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.scaler.step(self.optimizer); self.scaler.update(); self.scheduler.step(); self.step+=1
            total+=float(loss.detach())*accumulation; count+=1
        return total/max(count,1)
    @torch.no_grad()
    def evaluate(self,data:SequenceDataset,batch_size=16,max_batches=20):
        loader=DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=lambda b:collate(b,data.max_length)); self.model.eval(); total=count=0
        for i,(x,y) in enumerate(loader):
            if i>=max_batches: break
            x,y=x.to(self.device),y.to(self.device)
            with torch.amp.autocast("cuda",enabled=self.device=="cuda"): _,loss=self.model(x,y)
            total+=float(loss); count+=1
        return total/max(count,1)
