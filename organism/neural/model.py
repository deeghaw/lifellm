import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class ModelConfig:
    vocab_size:int=1000; d_model:int=128; n_layers:int=4; n_heads:int=4; d_ff:int=512; max_seq_len:int=256; dropout:float=0.1
    def __post_init__(self):
        if self.d_model%self.n_heads: raise ValueError("d_model must be divisible by n_heads")

class CausalSelfAttention(nn.Module):
    def __init__(self,c:ModelConfig): super().__init__(); self.h=c.n_heads; self.dk=c.d_model//c.n_heads; self.qkv=nn.Linear(c.d_model,3*c.d_model,bias=False); self.proj=nn.Linear(c.d_model,c.d_model,bias=False); self.drop=c.dropout
    def forward(self,x,mask=None):
        b,t,d=x.shape; q,k,v=self.qkv(x).chunk(3,-1); q=q.view(b,t,self.h,self.dk).transpose(1,2); k=k.view(b,t,self.h,self.dk).transpose(1,2); v=v.view(b,t,self.h,self.dk).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=self.drop if self.training else 0.0,is_causal=True); y=y.transpose(1,2).contiguous().view(b,t,d); return self.proj(y)

class Block(nn.Module):
    def __init__(self,c): super().__init__(); self.ln1=nn.LayerNorm(c.d_model); self.attn=CausalSelfAttention(c); self.ln2=nn.LayerNorm(c.d_model); self.mlp=nn.Sequential(nn.Linear(c.d_model,c.d_ff),nn.GELU(),nn.Linear(c.d_ff,c.d_model)); self.drop=nn.Dropout(c.dropout)
    def forward(self,x,mask=None):
        h=self.ln1(x); h=self.drop(self.attn(h,mask)); x=x+h; h=self.ln2(x); h=self.drop(self.mlp(h)); return x+h

class OrganismModel(nn.Module):
    def __init__(self,**kwargs): super().__init__(); self.config=ModelConfig(**kwargs); c=self.config; self.embed=nn.Embedding(c.vocab_size,c.d_model); self.pos=nn.Embedding(c.max_seq_len,c.d_model); self.blocks=nn.ModuleList([Block(c) for _ in range(c.n_layers)]); self.ln_f=nn.LayerNorm(c.d_model); self.head=nn.Linear(c.d_model,c.vocab_size,bias=False); self.head.weight=self.embed.weight; self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,nn.Linear): nn.init.normal_(m.weight,std=0.02); nn.init.zeros_(m.bias) if m.bias is not None else None
        elif isinstance(m,nn.Embedding): nn.init.normal_(m.weight,std=0.02)
    def forward(self,idx,targets=None):
        b,t=idx.shape; pos=torch.arange(t,device=idx.device).unsqueeze(0); x=self.embed(idx)+self.pos(pos)
        mask=torch.triu(torch.full((t,t),float('-inf'),device=idx.device),diagonal=1)[None,None]
        for block in self.blocks: x=block(x,mask)
        logits=self.head(self.ln_f(x)); loss=F.cross_entropy(logits.view(-1,logits.size(-1)),targets.view(-1),ignore_index=0) if targets is not None else None
        return logits,loss
    @torch.no_grad()
    def generate(self,prompt_ids:list[int],max_new:int=80,temperature:float=0.8,top_k:int=20,top_p:float=0.9,repetition_penalty:float=1.0,stop_ids:set[int]|None=None):
        ids=torch.tensor([prompt_ids],device=next(self.parameters()).device); out=[]
        for _ in range(max_new):
            logits,_=self(ids[:,-self.config.max_seq_len:]); logits=logits[:,-1]/max(temperature,1e-5); seen={int(i):repetition_penalty for i in ids[0]}
            for i,p in seen.items(): logits[0,i]/=p
            if top_k:
                values,indices=torch.topk(logits,top_k); logits=torch.full_like(logits,float('-inf')).scatter(-1,indices,values)
            probs=F.softmax(logits,dim=-1)
            if top_p<1: 
                s,idx=torch.sort(probs,descending=True); cum=s.cumsum(-1); keep=cum<=top_p; keep[...,0]=True; probs=torch.zeros_like(probs).scatter(-1,idx,torch.where(keep,s,torch.zeros_like(s)))
            nxt=torch.multinomial(probs.view(-1),1).view(1,1); ids=torch.cat([ids,nxt],1); token=int(nxt.item()); out.append(token)
            if stop_ids and token in stop_ids: break
        return out
    def parameter_count(self): return sum(p.numel() for p in self.parameters())
    def config_dict(self): return asdict(self.config)
