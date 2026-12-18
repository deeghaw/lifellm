from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import hashlib, json, random
import os
from ..knowledge.corpus import Corpus, Document

@dataclass
class ReplayBuffer:
    root:Path; entries:list[dict]=field(default_factory=list); max_entries:int=20000
    def __post_init__(self):
        self.root.mkdir(parents=True,exist_ok=True); original=self.entries; normalized=[]; seen=set()
        for entry in original:
            text=entry.get("text",""); source=str(entry.get("source","replay")); digest=entry.get("digest") or hashlib.sha256((source+"\0"+text).encode()).hexdigest(); content_digest=entry.get("content_digest") or hashlib.sha256(text.encode()).hexdigest()
            if content_digest in seen: continue
            seen.add(content_digest); normalized.append({**entry,"source":source,"digest":digest,"content_digest":content_digest})
        self.entries=normalized[-self.max_entries:]
        if self.entries!=original: self.save()
    @classmethod
    def load(cls,root:Path|str)->"ReplayBuffer":
        root=Path(root); path=root/"replay.json"
        if path.exists(): return cls(root,json.loads(path.read_text(encoding="utf-8")))
        return cls(root)
    def add(self,corpus:Corpus,source:str):
        known={e.get("content_digest") or hashlib.sha256(e.get("text","").encode()).hexdigest() for e in self.entries}
        changed=False
        for d in corpus.documents:
            if d.content_digest in known: continue
            self.entries.append({"text":d.text,"source":d.source,"domain":d.domain,"origin":source,"digest":d.digest,"content_digest":d.content_digest}); known.add(d.content_digest); changed=True
        if len(self.entries)>self.max_entries:
            self.entries=self.entries[-self.max_entries:]; changed=True
        if changed: self.save()
    def sample(self,limit:int=1000)->list[Document]:
        entries=self.entries.copy(); random.shuffle(entries); return [Document(e["text"],e.get("source","replay"),e.get("domain","geral")) for e in entries[:limit]]
    def save(self):
        path=self.root/"replay.json"; temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.entries,ensure_ascii=False),encoding="utf-8"); os.replace(temp,path)
    def __len__(self): return len(self.entries)
