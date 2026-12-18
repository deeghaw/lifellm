from __future__ import annotations
import hashlib, json, re, unicodedata
from pathlib import Path
from typing import Iterable
import torch

PAD, BOS, EOS, UNK, WB = "<pad>", "<bos>", "<eos>", "<unk>", "<wb>"
SUB_PREFIX, CHAR_PREFIX = "~", "#"

class Tokenizer:
    def __init__(self, vocab: dict[str, int] | None = None):
        self.special = [PAD, BOS, EOS, UNK, WB]
        self.vocab = vocab or {t: i for i, t in enumerate(self.special)}
        self.itos = {i: t for t, i in self.vocab.items()}
        self._segment_cache = None
        self.revision = self._revision()

    def _revision(self)->str:
        return hashlib.sha256(json.dumps(self.vocab, sort_keys=True).encode()).hexdigest()[:12]

    def _segments(self)->set[str]:
        if self._segment_cache is None:
            segs=set()
            for token in self.vocab:
                if token.startswith(CHAR_PREFIX): segs.add(token[1:])
                elif token.startswith(SUB_PREFIX): segs.add(token[1:])
            self._segment_cache=segs
        return self._segment_cache

    def _add(self,token:str)->bool:
        if token in self.vocab: return False
        self.vocab[token]=len(self.vocab); self.itos[self.vocab[token]]=token; self._segment_cache=None; return True

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return re.sub(r"\s+", " ", text).strip()

    def _encode_word(self, word: str) -> list[int]:
        if word in self.vocab: return [self.vocab[word]]
        segs=self._segments()
        if not segs: return [self.vocab[UNK]]
        target=word.lower()
        ids=[]; i=0; n=len(target)
        while i<n:
            best=None; best_len=0
            for L in range(min(8,n-i),0,-1):
                piece=target[i:i+L]
                if piece in segs:
                    best=piece; best_len=L; break
            if best is None:
                ch=CHAR_PREFIX+target[i]
                if ch in self.vocab: ids.append(self.vocab[ch]); i+=1; continue
                return [self.vocab[UNK]]
            ids.append(self.vocab[SUB_PREFIX+best] if SUB_PREFIX+best in self.vocab else self.vocab[CHAR_PREFIX+best])
            i+=best_len
        return ids

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab[BOS]]
        wb=self.vocab.get(WB)
        for token in self.normalize(text).split(" "):
            if wb is not None: ids.append(wb)
            ids.extend(self._encode_word(token))
        return ids + [self.vocab[EOS]]

    def decode(self, ids: Iterable[int]) -> str:
        out=[]; buf=""
        def flush():
            nonlocal buf
            if buf: out.append(buf); buf=""
        for i in ids:
            if isinstance(i, torch.Tensor): i=int(i.item())
            t=self.itos.get(int(i), UNK)
            if t==WB: flush(); continue
            if t in self.special: continue
            if t.startswith(SUB_PREFIX) or t.startswith(CHAR_PREFIX):
                buf+=t[1:]
            else:
                flush(); buf=t
        flush()
        return " ".join(out)

    def grow(self, documents: Iterable[str], max_additions: int) -> int:
        counts={}
        for doc in documents:
            for token in self.normalize(doc).split(" "):
                counts[token]=counts.get(token,0)+1
        candidates=[t for t,_ in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if t not in self.vocab]
        added=0
        for token in candidates[:max_additions]:
            if self._add(token): added+=1
        self.revision=self._revision(); return added

    def grow_characters(self, documents: Iterable[str]) -> int:
        added=0
        for doc in documents:
            for ch in self.normalize(doc):
                if not ch.isspace() and self._add(CHAR_PREFIX+ch): added+=1
        self.revision=self._revision(); return added

    def grow_ngrams(self, documents: Iterable[str], max_additions: int=500, min_n:int=3, max_n:int=8) -> int:
        counts={}
        for doc in documents:
            for word in self.normalize(doc).split(" "):
                w=word.lower()
                for n in range(min_n,min(max_n,len(w))+1):
                    for i in range(len(w)-n+1):
                        gram=w[i:i+n]
                        counts[gram]=counts.get(gram,0)+1
        candidates=[g for g,c in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if SUB_PREFIX+g not in self.vocab and g not in self.vocab]
        added=0
        for gram in candidates[:max_additions]:
            if self._add(SUB_PREFIX+gram): added+=1
        self.revision=self._revision(); return added

    def save(self,path:Path): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps({"vocab":self.vocab,"revision":self.revision},ensure_ascii=False),encoding="utf-8")
    @classmethod
    def load(cls,path:Path):
        d=json.loads(path.read_text(encoding="utf-8")); t=cls(d["vocab"]); t.revision=d.get("revision",t.revision); return t
