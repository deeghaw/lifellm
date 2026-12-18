from __future__ import annotations
import bz2, json, re, shutil, urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET

DEFAULT_DUMP_URL="https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles-multistream.xml.bz2"
USER_AGENT="ORGANISM-Research/0.1 (educational experiment)"

_MARKUP=re.compile(r"\{\{[^{}]*\}\}|\[\[([^\]|]*\|)?([^\]]*)\]\]|<ref[^>]*>.*?</ref>|<ref[^>]*/>|'{2,5}")

def clean_wikitext(text:str)->str:
    text=re.sub(r"<!--.*?-->","",text,flags=re.S)
    text=re.sub(r"<ref[^>]*>.*?</ref>","",text,flags=re.S)
    text=re.sub(r"<ref[^>]*/>","",text)
    text=re.sub(r"\{\{[^{}]*\}\}"," ",text)
    text=re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]",lambda m:m.group(2) or m.group(1) or "",text)
    text=re.sub(r"'{2,5}","",text)
    text=re.sub(r"<[^>]+>"," ",text)
    return re.sub(r"\s+"," ",text).strip()

def _open_dump(path:Path):
    if path.suffix==".bz2": return bz2.open(path,"rb")
    return open(path,"rb")

def iter_dump_pages(path:Path|str):
    """Extrai (titulo, texto_limpo) de um dump XML da MediaWiki (.xml ou .xml.bz2)."""
    with _open_dump(Path(path)) as fh:
        for _,elem in ET.iterparse(fh,events=("end",)):
            if not elem.tag.endswith("page"): continue
            title=""; text=""
            for node in elem.iter():
                if not isinstance(node.tag,str): continue
                if node.tag.endswith("title") and not title: title=node.text or ""
                elif node.tag.endswith("text"): text=node.text or ""
            elem.clear()
            cleaned=clean_wikitext(text)
            if title and len(cleaned)>=200: yield title,cleaned

def download_dump(url:str,dest:Path|str)->Path:
    """Baixa o dump com retomada via HTTP Range. Retorna o caminho final."""
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+".part")
    have=part.stat().st_size if part.exists() else 0
    headers={"User-Agent":USER_AGENT}
    if have: headers["Range"]=f"bytes={have}-"
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(req,timeout=120) as r, open(part,"ab") as f:
        if r.status==200 and have:
            f.seek(0); f.truncate()
        shutil.copyfileobj(r,f,1024*1024)
    part.replace(dest); return dest

def materialize(dump_path:Path|str,work_dir:Path|str)->tuple[Path,int]:
    """Converte o dump em articles.jsonl de forma retomavel. Retorna (jsonl, total_paginas)."""
    work=Path(work_dir); work.mkdir(parents=True,exist_ok=True)
    jsonl=work/"articles.jsonl"; done=work/".done"
    if done.exists() and jsonl.exists():
        return jsonl,sum(1 for _ in jsonl.open(encoding="utf-8"))
    total=0
    with jsonl.open("w",encoding="utf-8") as out:
        for title,text in iter_dump_pages(dump_path):
            out.write(json.dumps({"title":title,"text":text},ensure_ascii=False)+"\n"); total+=1
    done.write_text(str(total)); return jsonl,total

class DumpFeeder:
    """Mastiga o dump aos poucos: a cada feed(n) libera n artigos para o corpus."""
    def __init__(self,dump_path:Path|str,corpus_dir:Path|str,work_dir:Path|str):
        self.corpus_dir=Path(corpus_dir); self.corpus_dir.mkdir(parents=True,exist_ok=True)
        self.work=Path(work_dir); self.work.mkdir(parents=True,exist_ok=True)
        self.state_path=self.work/"feeder.json"
        self.state=json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {"offset":0,"fed":0,"file_index":0}
        self.jsonl,total=materialize(dump_path,self.work)
        self.total=total

    def remaining(self)->int: return max(0,self.total-self.state["offset"])

    def feed(self,n_articles:int=20,max_chars:int=20000)->list[Path]:
        if self.remaining()<=0: return []
        texts=[]; offset=self.state["offset"]
        with self.jsonl.open(encoding="utf-8") as fh:
            for i,line in enumerate(fh):
                if i<offset: continue
                try: obj=json.loads(line)
                except json.JSONDecodeError: continue
                text=obj.get("text","")[:max_chars]
                if text: texts.append((obj.get("title","artigo"),text))
                offset=i+1
                if len(texts)>=n_articles: break
        if not texts: return []
        self.state["offset"]=offset; self.state["fed"]+=len(texts); self.state["file_index"]+=1
        chunk=self.corpus_dir/f"feed-{self.state['file_index']:05d}.txt"
        chunk.write_text("\n\n".join(f"{t}\n{x}" for t,x in texts),encoding="utf-8")
        self.state_path.write_text(json.dumps(self.state)); return [chunk]
