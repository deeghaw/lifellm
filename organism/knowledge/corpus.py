from __future__ import annotations
import csv, hashlib, json
from dataclasses import dataclass
from pathlib import Path
import torch
from .tokenizer import Tokenizer

@dataclass(frozen=True)
class Document:
    text: str; source: str; domain: str="geral"; split: str="train"
    @property
    def digest(self)->str: return hashlib.sha256((self.source+"\0"+self.text).encode()).hexdigest()

class Corpus:
    def __init__(self,root:Path): self.root=root; self.documents=[]
    @classmethod
    def load(cls, paths:list[Path|str], tokenizer:Tokenizer, max_documents:int=100000)->"Corpus":
        corpus=cls(Path("data/knowledge")); seen=set()
        for item in paths:
            p=Path(item)
            files=[p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
            for f in files:
                if not f.is_file() or f.suffix.lower() not in {".txt",".md",".jsonl",".csv"}: continue
                raw=f.read_text(encoding="utf-8",errors="ignore")
                docs=corpus._documents(raw,f,tokenizer)
                for d in docs:
                    key=d.digest
                    if key in seen: continue
                    seen.add(key); corpus.documents.append(d)
                    if len(corpus.documents)>=max_documents: return corpus
        return corpus
    def _documents(self,raw:str,path:Path,tokenizer:Tokenizer)->list[Document]:
        suffix=path.suffix.lower(); domain=path.parent.name or "geral"; result=[]
        if suffix==".jsonl":
            for line in raw.splitlines():
                try: obj=json.loads(line); text=obj.get("text") or obj.get("content") or ""
                except json.JSONDecodeError: continue
                if text: result.append(Document(tokenizer.normalize(text),str(path),domain))
        elif suffix==".csv":
            for row in csv.reader(raw.splitlines()):
                text=" ".join(c for c in row if c)
                if text: result.append(Document(tokenizer.normalize(text),str(path),domain))
        else:
            chunks=[c.strip() for c in raw.replace("\r","\n").split("\n\n") if len(c.strip())>=20]
            result=[Document(tokenizer.normalize(c),str(path),domain) for c in chunks]
        return result
    def encode(self,tokenizer:Tokenizer,max_length:int=256)->list[torch.Tensor]:
        out=[]
        for d in self.documents:
            ids=tokenizer.encode(d.text)[:max_length]
            if len(ids)>=4: out.append(torch.tensor(ids,dtype=torch.long))
        return out
    def split(self)->tuple[list[torch.Tensor],list[torch.Tensor],list[torch.Tensor]]:
        encoded=self.encode_documents if False else None
        # Caller provides tokenizer through encode_sequences; this method is replaced by prepare().
        return [],[],[]
    def save_manifest(self,path:Path):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps([{"text":d.text,"source":d.source,"domain":d.domain,"digest":d.digest} for d in self.documents],ensure_ascii=False,indent=2),encoding="utf-8")
    def __len__(self): return len(self.documents)
