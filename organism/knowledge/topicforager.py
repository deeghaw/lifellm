from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
from pathlib import Path

from .wikipedia import page_extract, search_titles


class WikipediaTopicFeeder:
    """Busca artigos em português por tema e libera lotes incrementais."""

    def __init__(self, topics:list[str], corpus_dir:Path|str="data/wikipedia", work_dir:Path|str="runs/organism/topic_work"):
        self.topics=[topic.strip() for topic in topics if topic.strip()]
        if not self.topics: raise ValueError("Informe ao menos um tema para a Wikipédia.")
        self.corpus_dir=Path(corpus_dir); self.corpus_dir.mkdir(parents=True,exist_ok=True)
        self.work=Path(work_dir); self.work.mkdir(parents=True,exist_ok=True)
        self.tag=hashlib.sha1("\n".join(self.topics).encode()).hexdigest()[:10]
        self.state_path=self.work/f"topics-{self.tag}.json"
        self.state=json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {"topic_index":0,"page_index":0,"titles":[],"file_index":0,"fed":0}

    def remaining(self)->bool:
        return self.state["topic_index"]<len(self.topics)

    def _write_batch(self,items:list[tuple[str,str,str]])->list[Path]:
        if not items:
            self.state_path.write_text(json.dumps(self.state,ensure_ascii=False),encoding="utf-8")
            return []
        self.state["fed"]+=len(items); self.state["file_index"]+=1
        chunk=self.corpus_dir/f"topics-{self.tag}-{self.state['file_index']:05d}.txt"
        chunk.write_text("\n\n".join(f"{title}\n{text}" for title,text,_ in items),encoding="utf-8")
        metadata=[{"title":title,"url":"https://pt.wikipedia.org/wiki/"+urllib.parse.quote(title.replace(" ","_"),safe="()"),"query":query} for title,_,query in items]
        chunk.with_suffix(".metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
        self.state_path.write_text(json.dumps(self.state,ensure_ascii=False),encoding="utf-8")
        return [chunk]

    def feed(self,n_items:int=10,max_chars:int=20000)->list[Path]:
        items=[]
        while len(items)<n_items and self.remaining():
            topic_index=self.state["topic_index"]
            if not self.state["titles"]:
                try:
                    self.state["titles"]=search_titles(self.topics[topic_index],limit=50)
                except Exception as exc:
                    print(f"[forager:wikipedia] falha na busca '{self.topics[topic_index]}': {exc}",flush=True)
                    return []
                self.state["page_index"]=0
            if self.state["page_index"]>=len(self.state["titles"]):
                self.state["topic_index"]+=1; self.state["page_index"]=0; self.state["titles"]=[]
                continue
            title=self.state["titles"][self.state["page_index"]]
            try:
                text=page_extract(title)
            except Exception as exc:
                print(f"[forager:wikipedia] falha no artigo '{title}': {exc}",flush=True)
                if isinstance(exc,urllib.error.HTTPError) and 400<=exc.code<500 and exc.code!=429:
                    self.state["page_index"]+=1
                return self._write_batch(items)
            self.state["page_index"]+=1
            if len(text.strip())>=100:
                items.append((title,text[:max_chars],self.topics[topic_index]))
                print(f"[forager:wikipedia] {len(items)}/{n_items} · {title}",flush=True)
        return self._write_batch(items)
