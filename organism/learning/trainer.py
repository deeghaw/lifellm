from __future__ import annotations
from typing import Iterable
import os
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    torch.set_float32_matmul_precision("high")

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
    def __init__(self,model,lr=3e-4,device=None,T_max=100000):
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu"); model.to(self.device)
        self.use_amp=self.device=="cuda"; self.amp_dtype=torch.bfloat16; self.use_scaler=self.use_amp and os.environ.get("ORGANISM_FP16","0")=="1"
        self.scaler=torch.amp.GradScaler("cuda",enabled=self.use_scaler)
        self.batch_size=16 if self.device=="cuda" else 8
        self.optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=T_max,eta_min=lr*0.01); self.step=0
        if self.use_amp and os.environ.get("ORGANISM_COMPILE","0")=="1":
            try: self.model=torch.compile(model)
            except Exception: self.model=model
        else: self.model=model
    def _amp(self): return torch.amp.autocast("cuda",dtype=self.amp_dtype,enabled=self.use_amp)
    def train_epoch(self,data:SequenceDataset,batch_size=None,accumulation=1,max_batches=None):
        batch_size=batch_size or self.batch_size
        loader=DataLoader(data,batch_size=batch_size,shuffle=True,drop_last=True,num_workers=0,collate_fn=lambda b:collate(b,data.max_length)); total=0; count=0; self.model.train()
        for i,(x,y) in enumerate(loader):
            if max_batches and i>=max_batches: break
            x,y=x.to(self.device,non_blocking=True),y.to(self.device,non_blocking=True); self.optimizer.zero_grad(set_to_none=True)
            with self._amp():
                _,loss=self.model(x,y); loss=loss/accumulation
            if self.use_scaler: self.scaler.scale(loss).backward()
            else: loss.backward()
            if (i+1)%accumulation==0:
                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.scaler.step(self.optimizer); self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.optimizer.step()
                self.scheduler.step(); self.step+=1
            total+=float(loss.detach())*accumulation; count+=1
        return total/max(count,1)
    @torch.no_grad()
    def evaluate(self,data:SequenceDataset,batch_size=None,max_batches=20):
        batch_size=batch_size or self.batch_size
        loader=DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=lambda b:collate(b,data.max_length)); self.model.eval(); total=count=0
        for i,(x,y) in enumerate(loader):
            if i>=max_batches: break
            x,y=x.to(self.device,non_blocking=True),y.to(self.device,non_blocking=True)
            with self._amp(): _,loss=self.model(x,y)
            total+=float(loss); count+=1
        return total/max(count,1)
