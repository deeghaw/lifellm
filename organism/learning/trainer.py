from __future__ import annotations
from typing import Iterable
import os
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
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
def sequences(corpus,tokenizer,max_length=256,domains:Iterable[str]|None=None,cache:dict|None=None):
    result=[]; allowed=set(domains or [])
    for d in corpus.documents:
        if allowed and d.domain not in allowed: continue
        if d.ids is not None:
            ids=d.ids
            for i in range(0,len(ids)-1,max_length):
                chunk=ids[i:i+max_length+1]
                if len(chunk)>4: result.append(chunk)
            continue
        chunks=cache.get(d.digest) if cache is not None else None
        if chunks is None:
            ids=tokenizer.encode(d.text); chunks=[]
            for i in range(0,len(ids)-1,max_length):
                chunk=ids[i:i+max_length+1]
                if len(chunk)>4: chunks.append(chunk)
            if cache is not None: cache[d.digest]=chunks
        result.extend(chunks)
    return result

class Trainer:
    def __init__(self,model,lr=3e-4,device=None,T_max=100000):
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu"); model.to(self.device)
        self.use_amp=self.device=="cuda"; supports_bf16=self.use_amp and torch.cuda.is_bf16_supported()
        self.amp_dtype=torch.bfloat16 if supports_bf16 and os.environ.get("ORGANISM_FP16","0")!="1" else torch.float16
        self.use_scaler=self.use_amp and self.amp_dtype==torch.float16
        self.scaler=torch.amp.GradScaler("cuda",enabled=self.use_scaler)
        self.batch_size=32 if self.device=="cuda" else 8
        optimizer_args={"lr":lr,"weight_decay":0.01}
        if self.device=="cuda": optimizer_args["fused"]=True
        try: self.optimizer=torch.optim.AdamW(model.parameters(),**optimizer_args)
        except (TypeError,RuntimeError):
            optimizer_args.pop("fused",None); self.optimizer=torch.optim.AdamW(model.parameters(),**optimizer_args)
        self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=T_max,eta_min=lr*0.01); self.step=0
        has_moe=bool(getattr(model.config,"moe_layers",()))
        if self.use_amp and not has_moe and os.environ.get("ORGANISM_COMPILE","0")=="1":
            try: self.model=torch.compile(model)
            except Exception: self.model=model
        else: self.model=model
    def _amp(self): return torch.amp.autocast("cuda",dtype=self.amp_dtype,enabled=self.use_amp)
    def train_epoch(self,data:SequenceDataset,batch_size=None,accumulation=1,max_batches=None):
        batch_size=batch_size or self.batch_size
        sampler=None
        if max_batches and len(data)>max_batches*batch_size:
            sampled=random.sample(range(len(data)),max_batches*batch_size); sampler=SubsetRandomSampler(sampled)
        loader=DataLoader(data,batch_size=batch_size,shuffle=sampler is None,sampler=sampler,drop_last=False,num_workers=0,pin_memory=self.device=="cuda",collate_fn=lambda b:collate(b,data.max_length)); total=0; count=0; self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        for i,(x,y) in enumerate(loader):
            if max_batches and i>=max_batches: break
            x,y=x.to(self.device,non_blocking=True),y.to(self.device,non_blocking=True)
            with self._amp():
                _,loss=self.model(x,y); loss=loss/accumulation
            if self.use_scaler: self.scaler.scale(loss).backward()
            else: loss.backward()
            pending=(i+1)%accumulation
            final_batch=i+1==len(loader) or (max_batches and i+1>=max_batches)
            if pending and final_batch and accumulation>pending:
                scale=accumulation/pending
                for parameter in self.model.parameters():
                    if parameter.grad is not None: parameter.grad.mul_(scale)
            if pending==0 or final_batch:
                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer); torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.scaler.step(self.optimizer); self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True); self.scheduler.step(); self.step+=1
            total+=float(loss.detach())*accumulation; count+=1
        return total/max(count,1)

    def train_distillation(
        self,
        teacher,
        data: SequenceDataset,
        trainable_prefixes: tuple[str, ...],
        teacher_vocab_size: int,
        max_batches: int | None = None,
        temperature: float = 2.0,
        distill_weight: float = 0.7,
    ) -> dict[str, float | int]:
        """Fit newly added modules while matching the parent model on replay."""
        student = getattr(self.model, "_orig_mod", self.model)
        teacher = getattr(teacher, "_orig_mod", teacher).to(self.device)
        teacher.eval()
        teacher_grad_flags = [parameter.requires_grad for parameter in teacher.parameters()]
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

        trainable = []
        student_parameters = list(student.parameters())
        student_grad_flags = [parameter.requires_grad for parameter in student_parameters]
        for name, parameter in student.named_parameters():
            should_train = trainable_prefixes is None or any(name.startswith(prefix) for prefix in trainable_prefixes)
            parameter.requires_grad_(should_train)
            if should_train:
                trainable.append(parameter)
        if not trainable or not len(data):
            for parameter, requires_grad in zip(student_parameters, student_grad_flags):
                parameter.requires_grad_(requires_grad)
            for parameter, requires_grad in zip(teacher.parameters(), teacher_grad_flags):
                parameter.requires_grad_(requires_grad)
            return {"loss": 0.0, "token_loss": 0.0, "distill_loss": 0.0, "batches": 0}

        loader = DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=self.device == "cuda",
            collate_fn=lambda batch: collate(batch, data.max_length),
        )
        student.train()
        total = token_total = distill_total = 0.0
        updates = 0
        try:
            for index, (x, y) in enumerate(loader):
                if max_batches and index >= max_batches:
                    break
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                with torch.no_grad(), self._amp():
                    teacher_logits, _ = teacher(x)
                    teacher_logits = teacher_logits[..., :teacher_vocab_size].float()
                with self._amp():
                    student_logits, token_loss = self.model(x, y)
                    student_old_logits = student_logits[..., :teacher_vocab_size].float()
                    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
                    student_log_probs = F.log_softmax(student_old_logits / temperature, dim=-1)
                    distill_loss = F.kl_div(
                        student_log_probs,
                        teacher_probs,
                        reduction="none",
                    ).sum(dim=-1).mean() * (temperature ** 2)
                    loss = (1.0 - distill_weight) * token_loss + distill_weight * distill_loss

                self.optimizer.zero_grad(set_to_none=True)
                if self.use_scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    self.optimizer.step()
                self.scheduler.step()
                self.step += 1
                total += float(loss.detach())
                token_total += float(token_loss.detach())
                distill_total += float(distill_loss.detach())
                updates += 1
        finally:
            for parameter, requires_grad in zip(student_parameters, student_grad_flags):
                parameter.requires_grad_(requires_grad)
            for parameter, requires_grad in zip(teacher.parameters(), teacher_grad_flags):
                parameter.requires_grad_(requires_grad)

        return {
            "loss": total / max(updates, 1),
            "token_loss": token_total / max(updates, 1),
            "distill_loss": distill_total / max(updates, 1),
            "batches": updates,
        }

    @torch.no_grad()
    def evaluate(self,data:SequenceDataset,batch_size=None,max_batches=20):
        batch_size=batch_size or self.batch_size
        loader=DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=lambda b:collate(b,data.max_length)); self.model.eval(); total=count=0
        for i,(x,y) in enumerate(loader):
            if i>=max_batches: break
            x,y=x.to(self.device,non_blocking=True),y.to(self.device,non_blocking=True)
            with self._amp(): _,loss=self.model(x,y,include_auxiliary_loss=False)
            total+=float(loss); count+=1
        return total/max(count,1)

    @staticmethod
    def _pair_ids(pairs,tokenizer):
        ignored={tokenizer.vocab.get(token,0) for token in ("<pad>","<bos>","<eos>","<unk>","<wb>")}
        encoded=[]
        for questions,answer in pairs:
            if isinstance(questions,str): questions=[questions]
            variants=[[i for i in tokenizer.encode(question) if i not in ignored] for question in questions]
            variants=[q[:64] for q in variants if q]
            a=[i for i in tokenizer.encode(answer) if i not in ignored]
            if variants and a: encoded.append((variants,a[:96]))
        return encoded

    @staticmethod
    def _mean_embedding(ids,embedding,device):
        return embedding(torch.tensor(ids,dtype=torch.long,device=device)).mean(dim=0)

    def train_semantic_pairs(self,pairs,tokenizer,epochs=3,batch_size=16,max_batches=12,temperature=0.12):
        """Align each question representation with its paired answer, using in-batch negatives."""
        encoded=self._pair_ids(pairs,tokenizer)
        if len(encoded)<2: return 0.0
        base_model=getattr(self.model,"_orig_mod",self.model)
        embedding=base_model.embed
        total=0.0; updates=0
        self.model.train()
        for _ in range(max(1,epochs)):
            order=list(range(len(encoded))); random.shuffle(order)
            batches=0
            for start in range(0,len(order),batch_size):
                chosen=order[start:start+batch_size]
                if len(chosen)<2: continue
                self.optimizer.zero_grad(set_to_none=True)
                with self._amp():
                    questions=torch.stack([self._mean_embedding(random.choice(encoded[i][0]),embedding,self.device) for i in chosen])
                    answers=torch.stack([self._mean_embedding(encoded[i][1],embedding,self.device) for i in chosen])
                    questions=F.normalize(questions.float(),dim=-1)
                    answers=F.normalize(answers.float(),dim=-1)
                    logits=questions@answers.T/temperature
                    labels=torch.arange(len(chosen),device=self.device)
                    loss=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))*0.5
                if self.use_scaler:
                    self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(),1.0); self.scaler.step(self.optimizer); self.scaler.update()
                else:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(base_model.parameters(),1.0); self.optimizer.step()
                self.scheduler.step(); self.step+=1; total+=float(loss.detach()); updates+=1; batches+=1
                if max_batches and batches>=max_batches: break
        return total/max(updates,1)

    @torch.no_grad()
    def evaluate_semantic_pairs(self,pairs,tokenizer,temperature=0.12):
        """Measure question-to-answer retrieval on pairs held out from alignment updates."""
        encoded=self._pair_ids(pairs,tokenizer)
        if len(encoded)<2: return {"loss":float("inf"),"top1":0.0,"pairs":len(encoded)}
        base_model=getattr(self.model,"_orig_mod",self.model); embedding=base_model.embed
        questions=torch.stack([self._mean_embedding(variants[0],embedding,self.device) for variants,_ in encoded])
        answers=torch.stack([self._mean_embedding(a,embedding,self.device) for _,a in encoded])
        questions=F.normalize(questions.float(),dim=-1); answers=F.normalize(answers.float(),dim=-1)
        logits=questions@answers.T/temperature
        labels=torch.arange(len(encoded),device=self.device)
        return {"loss":float(F.cross_entropy(logits,labels)),"top1":float((logits.argmax(dim=-1)==labels).float().mean()),"pairs":len(encoded)}
