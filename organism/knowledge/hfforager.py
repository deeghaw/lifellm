from __future__ import annotations
import json, logging, re
import hashlib
from pathlib import Path

for _name in ("huggingface_hub.repocard","datasets"):
    logging.getLogger(_name).setLevel(logging.ERROR)

DEFAULT_REPO="Itau-Unibanco/Aurora-PT"
_CONVERT_REVISION="refs/convert/parquet"
_BATCH_ROWS=4096

def _api():
    from huggingface_hub import HfApi
    return HfApi()

def list_shards(repo_id:str=DEFAULT_REPO,config:str|None=None,split:str|None=None)->list[str]:
    api=_api()
    files=api.list_repo_files(repo_id,repo_type="dataset",revision=_CONVERT_REVISION)
    shards=sorted(f for f in files if f.endswith(".parquet"))
    if not shards:
        files=api.list_repo_files(repo_id,repo_type="dataset")
        shards=sorted(f for f in files if f.endswith(".parquet"))
    if config:
        shards=[s for s in shards if f"/{config}/" in "/"+s or s.startswith(config+"/")]
    if split and split!="all":
        matched=[s for s in shards if f"/{split}/" in "/"+s]
        if matched: shards=matched
    return shards

def _download_shard(repo_id:str,shard:str)->Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id,shard,repo_type="dataset",revision=_CONVERT_REVISION))

class _ShardReader:
    """Iterador preguiçoso sobre um shard parquet: lê batches sob demanda."""
    def __init__(self,path:Path):
        import pyarrow.parquet as pq
        self.pf=pq.ParquetFile(path)
        self._it=self.pf.iter_batches(batch_size=_BATCH_ROWS)
        self._buf=[]
        self.rows_read=0
    def _fill(self):
        try:
            batch=next(self._it)
        except StopIteration:
            return False
        self.rows_read+=batch.num_rows
        cols=batch.to_pydict()
        n=len(next(iter(cols.values()))) if cols else 0
        self._buf=[{k:cols[k][i] for k in cols} for i in range(n)]
        return True
    def next_row(self):
        while not self._buf:
            if not self._fill(): return None
        return self._buf.pop(0)
    def skip_rows(self,n:int):
        while n>0:
            while self._buf and n>0: self._buf.pop(0); n-=1
            if n>0 and not self._fill(): break

def _clean(text:object)->str:
    return re.sub(r"\s+"," ",str(text or "")).strip()

class HFFeeder:
    """Forrageador: libera lotes de textos do dataset HF por ciclo, com cursor persistente.

    Lê os shards parquet sob demanda via pyarrow — nunca carrega um shard inteiro.
    """
    def __init__(self,repo_id:str=DEFAULT_REPO,corpus_dir:Path|str="data/aurora",work_dir:Path|str="runs/organism/hf_work",split:str="train",text_field:str="text",title_field:str|None=None,config:str|None=None):
        self.repo_id=repo_id; self.split=split; self.text_field=text_field; self.title_field=title_field; self.config=config
        self.corpus_dir=Path(corpus_dir); self.corpus_dir.mkdir(parents=True,exist_ok=True)
        self.work=Path(work_dir); self.work.mkdir(parents=True,exist_ok=True)
        raw_tag=(repo_id.replace("/","__")+("__"+config if config else ""))
        self.tag=re.sub(r"[^A-Za-z0-9_-]+","_",raw_tag)[:36]+"-"+hashlib.sha1(f"{repo_id}|{config}|{split}|{text_field}|{title_field}".encode()).hexdigest()[:8]
        legacy_state=self.work/f"feeder-{raw_tag}.json"
        self.state_path=legacy_state if legacy_state.exists() else self.work/f"feeder-{self.tag}.json"
        self.state=json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {"shard_index":0,"rows_in_shard":0,"fed":0,"file_index":0}
        self.state.setdefault("rows_in_shard",self.state.get("row_offset",0))
        self.shards=list_shards(repo_id,config,self.split)
        if not self.shards: raise ValueError(f"Nenhum shard parquet encontrado para {repo_id} config={config}")
        self._reader=None
        self._open_current()

    def _open_current(self):
        if self.state["shard_index"]>=len(self.shards):
            self._reader=None; return
        shard=self.shards[self.state["shard_index"]]
        print(f"[forager] shard {self.state['shard_index']+1}/{len(self.shards)}: {shard}",flush=True)
        path=_download_shard(self.repo_id,shard)
        self._reader=_ShardReader(path)
        if self.state["rows_in_shard"]:
            print(f"[forager] retomando em {self.state['rows_in_shard']} linhas",flush=True)
            self._reader.skip_rows(self.state["rows_in_shard"])

    def remaining(self)->bool: return self.state["shard_index"]<len(self.shards)

    def _next_valid(self,max_chars:int):
        while True:
            row=self._reader.next_row()
            if row is None:
                return None
            self.state["rows_in_shard"]+=1
            if isinstance(row,dict):
                text=_clean(row.get(self.text_field,""))[:max_chars]
                title=_clean(row.get(self.title_field,"")) if self.title_field else ""
            else:
                text=_clean(row)[:max_chars]; title=""
            if len(text)>=100: return (title or "documento",text)

    def feed(self,n_articles:int=20,max_chars:int=20000)->list[Path]:
        texts=[]
        while len(texts)<n_articles and self.remaining():
            item=self._next_valid(max_chars)
            if item is None:
                self.state["shard_index"]+=1; self.state["rows_in_shard"]=0
                self._open_current()
                continue
            texts.append(item)
        if not texts: return []
        self.state["fed"]+=len(texts); self.state["file_index"]+=1
        chunk=self.corpus_dir/f"feed-{self.tag}-{self.state['file_index']:05d}.txt"
        chunk.write_text("\n\n".join(f"{t}\n{x}" for t,x in texts),encoding="utf-8")
        self.state_path.write_text(json.dumps(self.state)); return [chunk]
