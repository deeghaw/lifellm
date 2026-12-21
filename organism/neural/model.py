import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class ModelConfig:
    vocab_size:int=1000; d_model:int=128; n_layers:int=4; n_heads:int=4; d_ff:int=512; max_seq_len:int=256; dropout:float=0.1
    moe_layers:tuple[int,...]=(); num_experts:int=4; moe_top_k:int=2; moe_aux_loss_weight:float=0.01; head_tied:bool=True
    def __post_init__(self):
        if self.d_model%self.n_heads: raise ValueError("d_model must be divisible by n_heads")
        object.__setattr__(self,"moe_layers",tuple(int(i) for i in self.moe_layers))
        if any(i<0 or i>=self.n_layers for i in self.moe_layers): raise ValueError("moe_layers contains an invalid layer index")
        if self.moe_layers and (self.num_experts<2 or not 1<=self.moe_top_k<=self.num_experts): raise ValueError("invalid mixture-of-experts configuration")

class CausalSelfAttention(nn.Module):
    def __init__(self,c:ModelConfig): super().__init__(); self.h=c.n_heads; self.dk=c.d_model//c.n_heads; self.qkv=nn.Linear(c.d_model,3*c.d_model,bias=False); self.proj=nn.Linear(c.d_model,c.d_model,bias=False); self.drop=c.dropout
    def forward(self,x,mask=None):
        b,t,d=x.shape; q,k,v=self.qkv(x).chunk(3,-1); q=q.view(b,t,self.h,self.dk).transpose(1,2); k=k.view(b,t,self.h,self.dk).transpose(1,2); v=v.view(b,t,self.h,self.dk).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=self.drop if self.training else 0.0,is_causal=True); y=y.transpose(1,2).contiguous().view(b,t,d); return self.proj(y)

class SparseMixtureOfExperts(nn.Module):
    """Top-k token router with a differentiable expert load-balancing loss."""
    def __init__(self,d_model:int,d_ff:int,num_experts:int,top_k:int):
        super().__init__()
        self.num_experts=num_experts
        self.top_k=top_k
        self.router=nn.Linear(d_model,num_experts,bias=False)
        nn.init.normal_(self.router.weight,std=0.01)
        self.experts=nn.ModuleList([
            nn.Sequential(nn.Linear(d_model,d_ff),nn.GELU(),nn.Linear(d_ff,d_model))
            for _ in range(num_experts)
        ])
        self._routing_load_sum=None
        self._routing_probability_sum=None
        self._routing_token_count=0
        self.logit_boost=None

    def reset_routing_stats(self):
        self._routing_load_sum=None
        self._routing_probability_sum=None
        self._routing_token_count=0

    def routing_metrics(self):
        count=float(self._routing_token_count.item()) if isinstance(self._routing_token_count,torch.Tensor) else float(self._routing_token_count)
        if count<=0.0 or self._routing_load_sum is None:
            return None
        load=(self._routing_load_sum/count).detach().cpu()
        probability=(self._routing_probability_sum/count).detach().cpu()
        return {
            "expert_load":[float(value) for value in load],
            "router_probability":[float(value) for value in probability],
            "active_experts":int((load>0).sum().item()),
        }

    def forward(self,x,token_mask=None,calculate_auxiliary_loss=True):
        flat=x.reshape(-1,x.shape[-1])
        router_logits=mlp_logits=self.router(flat).float()
        if self.logit_boost:
            count,value=self.logit_boost
            router_logits=mlp_logits.clone()
            router_logits[..., -count:]=router_logits[..., -count:]+value
        probabilities=F.softmax(router_logits,dim=-1)
        top_probabilities,top_indices=probabilities.topk(self.top_k,dim=-1)
        top_probabilities=top_probabilities/top_probabilities.sum(dim=-1,keepdim=True).clamp_min(1e-9)
        route_weights=torch.zeros_like(probabilities)
        route_weights.scatter_add_(1,top_indices,top_probabilities)
        # Batched expert evaluation avoids data-dependent torch.where GPU->CPU syncs.
        compute_dtype=torch.get_autocast_dtype("cuda") if (flat.is_cuda and torch.is_autocast_enabled("cuda")) else flat.dtype
        inputs=flat.to(compute_dtype)
        w1=torch.stack([expert[0].weight for expert in self.experts]).to(compute_dtype)
        b1=torch.stack([expert[0].bias for expert in self.experts]).to(compute_dtype)
        w2=torch.stack([expert[2].weight for expert in self.experts]).to(compute_dtype)
        b2=torch.stack([expert[2].bias for expert in self.experts]).to(compute_dtype)
        hidden=F.gelu(torch.matmul(inputs,w1.transpose(-1,-2))+b1.unsqueeze(1))
        expert_out=torch.bmm(hidden,w2.transpose(-1,-2))+b2.unsqueeze(1)
        output=(expert_out*route_weights.T.to(compute_dtype).unsqueeze(-1)).sum(dim=0).to(flat.dtype)

        auxiliary_loss=probabilities.sum()*0.0
        one_hot=F.one_hot(top_indices,num_classes=self.num_experts).to(probabilities.dtype)
        if token_mask is not None:
            valid_f=token_mask.reshape(-1).to(probabilities.dtype)
            n_valid=valid_f.sum()
            denom=n_valid.clamp_min(1.0)
            importance=(probabilities*valid_f.unsqueeze(-1)).sum(dim=0)/denom
            load=(one_hot*valid_f.view(-1,1,1)).sum(dim=(0,1))/(denom*self.top_k)
        else:
            n_valid=torch.tensor(float(flat.shape[0]),dtype=probabilities.dtype,device=flat.device)
            importance=probabilities.mean(dim=0)
            load=one_hot.sum(dim=(0,1))/(max(flat.shape[0],1)*self.top_k)
        if calculate_auxiliary_loss:
            auxiliary_loss=self.num_experts*(load.detach()*importance).sum()
        with torch.no_grad():
            if self._routing_load_sum is None:
                self._routing_load_sum=torch.zeros_like(load)
                self._routing_probability_sum=torch.zeros_like(importance)
                self._routing_token_count=torch.zeros((),dtype=torch.float32,device=flat.device)
            self._routing_load_sum.add_(load*n_valid)
            self._routing_probability_sum.add_(importance*n_valid)
            self._routing_token_count.add_(n_valid)
        return output.reshape_as(x),auxiliary_loss

class Block(nn.Module):
    def __init__(self,c,layer_index):
        super().__init__(); self.ln1=nn.LayerNorm(c.d_model); self.attn=CausalSelfAttention(c); self.ln2=nn.LayerNorm(c.d_model)
        if layer_index in c.moe_layers:
            self.mlp=SparseMixtureOfExperts(c.d_model,c.d_ff,c.num_experts,c.moe_top_k)
        else:
            self.mlp=nn.Sequential(nn.Linear(c.d_model,c.d_ff),nn.GELU(),nn.Linear(c.d_ff,c.d_model))
        self.drop=nn.Dropout(c.dropout)
    def forward(self,x,mask=None,token_mask=None,include_auxiliary_loss=True):
        h=self.ln1(x); h=self.drop(self.attn(h,mask)); x=x+h; h=self.ln2(x)
        if isinstance(self.mlp,SparseMixtureOfExperts):
            h,auxiliary_loss=self.mlp(h,token_mask,include_auxiliary_loss)
        else:
            h=self.mlp(h); auxiliary_loss=None
        h=self.drop(h)
        return x+h,auxiliary_loss

class OrganismModel(nn.Module):
    def __init__(self,**kwargs):
        super().__init__(); self.config=ModelConfig(**kwargs); c=self.config
        self.embed=nn.Embedding(c.vocab_size,c.d_model); self.pos=nn.Embedding(c.max_seq_len,c.d_model)
        self.blocks=nn.ModuleList([Block(c,i) for i in range(c.n_layers)]); self.ln_f=nn.LayerNorm(c.d_model)
        self.head=nn.Linear(c.d_model,c.vocab_size,bias=False)
        if c.head_tied: self.head.weight=self.embed.weight
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,nn.Linear): nn.init.normal_(m.weight,std=0.02); nn.init.zeros_(m.bias) if m.bias is not None else None
        elif isinstance(m,nn.Embedding): nn.init.normal_(m.weight,std=0.02)
    @staticmethod
    @torch.no_grad()
    def initialize_identity_block(block):
        """Make a residual block initially return its input unchanged."""
        block.attn.proj.weight.zero_()
        experts=block.mlp.experts if isinstance(block.mlp,SparseMixtureOfExperts) else [block.mlp]
        for expert in experts:
            expert[-1].weight.zero_()
            if expert[-1].bias is not None:
                expert[-1].bias.zero_()
    def reset_moe_routing_stats(self):
        for block in self.blocks:
            if isinstance(block.mlp,SparseMixtureOfExperts): block.mlp.reset_routing_stats()
    def moe_routing_metrics(self):
        return {str(index):block.mlp.routing_metrics() for index,block in enumerate(self.blocks) if isinstance(block.mlp,SparseMixtureOfExperts) and block.mlp.routing_metrics() is not None}
    def forward(self,idx,targets=None,include_auxiliary_loss=True):
        b,t=idx.shape; pos=torch.arange(t,device=idx.device).unsqueeze(0); x=self.embed(idx)+self.pos(pos)
        token_mask=targets.ne(0) if targets is not None else None; auxiliary_losses=[]
        for block in self.blocks:
            x,auxiliary_loss=block(x,None,token_mask,include_auxiliary_loss and targets is not None)
            if auxiliary_loss is not None: auxiliary_losses.append(auxiliary_loss)
        logits=self.head(self.ln_f(x)); loss=F.cross_entropy(logits.view(-1,logits.size(-1)),targets.view(-1),ignore_index=0) if targets is not None else None
        if loss is not None and include_auxiliary_loss and auxiliary_losses:
            loss=loss+self.config.moe_aux_loss_weight*torch.stack(auxiliary_losses).sum()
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
