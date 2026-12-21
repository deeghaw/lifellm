from __future__ import annotations
import json, re, zipfile
import hashlib
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from ..core.paths import source_key

_SKIP_TAGS={"script","style","head","title"}

class _TextExtractor(HTMLParser):
    """Extrai texto corrido de XHTML, ignorando script/style/head."""
    def __init__(self):
        super().__init__(convert_charrefs=True); self.parts=[]; self._skip=0
    def handle_starttag(self,tag,attrs):
        if tag in _SKIP_TAGS: self._skip+=1
        elif tag in {"p","div","br","li","tr","h1","h2","h3","h4","section","article"} and not self._skip: self.parts.append("\n")
    def handle_endtag(self,tag):
        if tag in _SKIP_TAGS and self._skip: self._skip-=1
        elif tag in {"p","div","li","tr","h1","h2","h3","h4","section","article"} and not self._skip: self.parts.append("\n")
    def handle_data(self,data):
        if not self._skip: self.parts.append(data)
    def text(self)->str:
        return re.sub(r"[ \t]+"," ","".join(self.parts))

def _opf_path(zf:zipfile.ZipFile)->str|None:
    try:
        container=zf.read("META-INF/container.xml").decode("utf-8","ignore")
        m=re.search(r'full-path="([^"]+)"',container)
        if m and m.group(1) in zf.namelist(): return m.group(1)
    except KeyError: pass
    for name in zf.namelist():
        if name.lower().endswith(".opf"): return name
    return None

def _spine_docs(zf:zipfile.ZipFile,opf:str)->list[tuple[str,str]]:
    """Retorna [(href, titulo)] na ordem de leitura do livro."""
    base=str(Path(opf).parent).replace("\\","/") if str(Path(opf).parent)!="." else ""
    root=ET.fromstring(zf.read(opf))
    ns="{http://www.idpf.org/2007/opf}"; base_ns="{http://www.idpf.org/2007/opf}"
    manifest={}
    for item in root.iter():
        if item.tag.endswith("}item") or item.tag=="item":
            manifest[item.get("id")]=(item.get("href",""),item.get("media-type",""))
    docs=[]
    for el in root.iter():
        if el.tag.endswith("}itemref") or el.tag=="itemref":
            href,mt=manifest.get(el.get("idref"),("",""))
            if not href or not (mt.startswith("application/xhtml") or mt=="text/html" or href.lower().endswith((".xhtml",".html",".htm"))): continue
            full=href if not base else base+"/"+href
            docs.append((full,str(Path(href).stem)))
    return docs

class EpubBook:
    """Leitura preguiçosa de um .epub: abre o zip uma vez e itera os capítulos."""
    def __init__(self,path:Path|str):
        self.path=Path(path); self.title=self.path.stem; self._zf=None; self._docs=None; self._idx=0
    def open(self)->bool:
        try:
            self._zf=zipfile.ZipFile(self.path); opf=_opf_path(self._zf)
            if not opf: return False
            self._docs=_spine_docs(self._zf,opf); return bool(self._docs)
        except (zipfile.BadZipFile,OSError,ET.ParseError,KeyError):
            self.close(); return False
    def close(self):
        if self._zf: self._zf.close()
        self._zf=None; self._docs=None
    def next_chapter(self)->tuple[str,str]|None:
        """Próximo capítulo como (titulo, texto) ou None no fim do livro."""
        if not self._docs: return None
        while self._idx<len(self._docs):
            href,title=self._docs[self._idx]; self._idx+=1
            try: raw=self._zf.read(href).decode("utf-8","ignore")
            except KeyError: continue
            parser=_TextExtractor(); parser.feed(raw)
            text=re.sub(r"\n{3,}","\n\n","\n".join(l.strip() for l in parser.text().splitlines() if l.strip())).strip()
            text=re.sub(r"\s+"," ",text)
            if len(text)>=200: return (title or self.title,text)
        return None
    @property
    def finished(self)->bool: return self._docs is None or self._idx>=len(self._docs)
    def __enter__(self): self.open(); return self
    def __exit__(self,*_): self.close()

class EpubFeeder:
    """Forrageador: lê os .epub de um diretório capítulo a capítulo, um pedaço por ciclo.

    Mantém cursor persistente (livro, capítulo, arquivo emitido) para retomar
    de onde parou entre sessões. Cada feed() grava um feed-XXXXX.txt no corpus.
    """
    def __init__(self,books_dir:Path|str="data/578 Livros",corpus_dir:Path|str="data/livros",work_dir:Path|str="runs/organism/epub_work",max_chars:int=48000):
        self.books_dir=Path(books_dir); self.corpus_dir=Path(corpus_dir); self.corpus_dir.mkdir(parents=True,exist_ok=True)
        self.max_chars=max(500,int(max_chars))
        base=Path(work_dir); base.mkdir(parents=True,exist_ok=True); source=source_key(self.books_dir)
        tag=hashlib.sha1(source.encode()).hexdigest()[:10]; marker=base/"source.json"
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("books")!=source:
            self.work=base/f"books-{tag}"
        else:
            self.work=base
        self.work.mkdir(parents=True,exist_ok=True)
        (self.work/"source.json").write_text(json.dumps({"books":source}),encoding="utf-8")
        self.tag=tag
        self.state_path=self.work/"feeder.json"
        self.state=json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {"book_index":0,"chapter_index":0,"fed":0,"file_index":0}
        self.books=sorted(p for p in self.books_dir.glob("*.epub") if p.is_file()) if self.books_dir.is_dir() else []
        if not self.books: raise ValueError(f"Nenhum .epub encontrado em {self.books_dir}")
        self._book=None
        self._open_current()

    def _open_current(self):
        if self._book: self._book.close(); self._book=None
        while self.state["book_index"]<len(self.books):
            book=EpubBook(self.books[self.state["book_index"]])
            if book.open():
                book._idx=self.state.get("chapter_index",0)
                self._book=book; return
            book.close(); self.state["book_index"]+=1; self.state["chapter_index"]=0
        self.state["book_index"]=len(self.books)

    def remaining(self)->bool: return self.state["book_index"]<len(self.books)

    def _next_chapter(self,max_chars:int)->tuple[str,str,str]|None:
        while self.remaining():
            if self._book is None: self._open_current()
            book_path=self.books[self.state["book_index"]]
            item=self._book.next_chapter() if self._book else None
            if item is None:
                self._book.close(); self._book=None; self.state["book_index"]+=1; continue
            title,text=item
            finished=self._book.finished
            if finished:
                self._book.close(); self._book=None; self.state["book_index"]+=1; self.state["chapter_index"]=0
            else:
                self.state["chapter_index"]=self._book._idx
            return (book_path.stem,title,text[:max_chars])
        return None

    def feed(self,n_items:int=20,max_chars:int|None=None)->list[Path]:
        """Libera até n_items capítulos (de um ou mais livros) como um arquivo de texto."""
        limit=self.max_chars if max_chars is None else max(500,int(max_chars))
        parts=[]
        while len(parts)<n_items and self.remaining():
            item=self._next_chapter(limit)
            if item is None: break
            book,title,text=item; parts.append((book,title,text))
        if not parts: return []
        self.state["fed"]+=len(parts); self.state["file_index"]+=1
        chunk=self.corpus_dir/f"books-{self.tag}-{self.state['file_index']:05d}.txt"
        chunk.write_text("\n\n".join(f"{b} — {t}\n{x}" for b,t,x in parts),encoding="utf-8")
        self.state_path.write_text(json.dumps(self.state,ensure_ascii=False),encoding="utf-8")
        return [chunk]
