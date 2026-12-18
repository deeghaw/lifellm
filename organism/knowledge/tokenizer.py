from __future__ import annotations
import hashlib, json, re, unicodedata
from pathlib import Path
from typing import Iterable
import torch

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

class Tokenizer:
    def __init__(self, vocab: dict[str, int] | None = None):
        self.special = [PAD, BOS, EOS, UNK]
        self.vocab = vocab or {t: i for i, t in enumerate(self.special)}
        self.itos = {i: t for t, i in self.vocab.items()}
        self.revision = hashlib.sha256(json.dumps(self.vocab, sort_keys=True).encode()).hexdigest()[:12]
    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return re.sub(r"\s+", " ", text).strip()
    def encode(self, text: str) -> list[int]:
        ids = [self.vocab[BOS]]
        for token in self.normalize(text).split(" "):
            ids.append(self.vocab.get(token, self.vocab[UNK]))
        return ids + [self.vocab[EOS]]
    def decode(self, ids: Iterable[int]) -> str:
        out=[]
        for i in ids:
            if isinstance(i, torch.Tensor): i=int(i.item())
            t=self.itos.get(int(i), UNK)
            if t not in self.special: out.append(t)
        return " ".join(out)
    def grow(self, documents: Iterable[str], max_additions: int) -> int:
        counts={}
        for doc in documents:
            for token in self.normalize(doc).split(" "):
                counts[token]=counts.get(token,0)+1
        candidates=[t for t,n in sorted(counts.items(), key=lambda x:(-x[1],x[0])) if t not in self.vocab]
        for token in candidates[:max_additions]:
            self.vocab[token]=len(self.vocab); self.itos[self.vocab[token]]=token
        self.revision=hashlib.sha256(json.dumps(self.vocab, sort_keys=True).encode()).hexdigest()[:12]
        return min(max_additions,len(candidates))
    def save(self,path:Path): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps({"vocab":self.vocab,"revision":self.revision},ensure_ascii=False),encoding="utf-8")
    @classmethod
    def load(cls,path:Path):
        d=json.loads(path.read_text(encoding="utf-8")); t=cls(d["vocab"]); t.revision=d.get("revision",t.revision); return t
