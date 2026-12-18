from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json, random
from ..knowledge.corpus import Corpus, Document

@dataclass
class ReplayBuffer:
    root:Path; entries:list[dict]=field(default_factory=list)
    def __post_init__(self): self.root.mkdir(parents=True,exist_ok=True)
    @classmethod
    def load(cls,root:Path|str)->"ReplayBuffer":
        root=Path(root); path=root/"replay.json"
        if path.exists(): return cls(root,json.loads(path.read_text(encoding="utf-8")))
        return cls(root)
    def add(self,corpus:Corpus,source:str):
        for d in corpus.documents:
            self.entries.append({"text":d.text,"source":d.source,"domain":d.domain,"origin":source})
        self.save()
    def sample(self,limit:int=1000)->list[Document]:
        entries=self.entries.copy(); random.shuffle(entries); return [Document(e["text"],e.get("source","replay"),e.get("domain","geral")) for e in entries[:limit]]
    def save(self): (self.root/"replay.json").write_text(json.dumps(self.entries,ensure_ascii=False),encoding="utf-8")
    def __len__(self): return len(self.entries)
