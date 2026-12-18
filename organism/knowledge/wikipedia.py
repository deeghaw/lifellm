from __future__ import annotations
import email.utils
from contextlib import contextmanager
import json
import math
import os
import struct
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
import time

USER_AGENT="ORGANISM-Research/0.2 (https://github.com/deeghaw/lifellm)"
API="https://pt.wikipedia.org/w/api.php"
MIN_REQUEST_INTERVAL=1.1
MAX_RETRIES=6
_request_lock=threading.Lock()
_rate_path=Path(tempfile.gettempdir())/"organism-wikipedia-api-rate.bin"

def _open_rate_file():
    _rate_path.parent.mkdir(parents=True,exist_ok=True)
    with _rate_path.open("ab") as initializer:
        if _rate_path.stat().st_size<9:
            initializer.write(b"\0"*9); initializer.flush()
    return _rate_path.open("r+b")

def _lock_rate_file(handle):
    handle.seek(0)
    if os.name=="nt":
        import msvcrt
        while True:
            try: msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1); return
            except OSError: time.sleep(0.05)
    else:
        import fcntl
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX)

def _unlock_rate_file(handle):
    handle.seek(0)
    if os.name=="nt":
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(),fcntl.LOCK_UN)

def _read_next_request(handle)->float:
    handle.seek(1); data=handle.read(8)
    return struct.unpack(">d",data)[0] if len(data)==8 else 0.0

def _write_next_request(handle,when:float):
    handle.seek(1); handle.write(struct.pack(">d",when)); handle.truncate(9); handle.flush()

@contextmanager
def _rate_guard():
    with _request_lock:
        handle=_open_rate_file(); _lock_rate_file(handle)
        try:
            yield handle
        finally:
            _unlock_rate_file(handle); handle.close()

def _retry_after(value:str|None)->float|None:
    if not value: return None
    try: return max(0.0,float(value))
    except ValueError:
        try: return max(0.0,email.utils.parsedate_to_datetime(value).timestamp()-time.time())
        except (TypeError,ValueError,OverflowError): return None

@contextmanager
def _request_slot():
    with _rate_guard() as handle:
        delay=max(0.0,_read_next_request(handle)-time.time())
        if delay: time.sleep(delay)
        _write_next_request(handle,time.time()+MIN_REQUEST_INTERVAL)
        yield

def _defer_requests(seconds:float):
    with _rate_guard() as handle:
        _write_next_request(handle,max(_read_next_request(handle),time.time()+seconds))

def _backoff(attempt:int,retry_after:str|None=None,lag:object=None)->float:
    advised=_retry_after(retry_after) or 0.0
    try: lag_delay=max(0.0,float(lag))
    except (TypeError,ValueError): lag_delay=0.0
    return max(5.0,2.0**attempt,advised,math.ceil(lag_delay))

def _get(params:dict,timeout:int=30)->dict:
    params={**params,"format":"json","formatversion":"2","maxlag":5}
    url=API+"?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={"User-Agent":USER_AGENT,"Accept":"application/json"})
    for attempt in range(MAX_RETRIES):
        try:
            with _request_slot():
                with urllib.request.urlopen(req,timeout=timeout) as response:
                    payload=json.loads(response.read().decode("utf-8")); retry_after=response.headers.get("Retry-After")
        except urllib.error.HTTPError as exc:
            if exc.code not in {429,502,503,504} or attempt==MAX_RETRIES-1: raise
            delay=_backoff(attempt,exc.headers.get("Retry-After") if exc.headers else None)
            _defer_requests(delay)
            print(f"[wikipedia] HTTP {exc.code}; aguardando {delay:.0f}s antes de tentar novamente",flush=True)
            continue
        except (urllib.error.URLError,TimeoutError) as exc:
            if attempt==MAX_RETRIES-1: raise
            delay=_backoff(attempt)
            _defer_requests(delay)
            print(f"[wikipedia] falha temporária ({exc}); aguardando {delay:.0f}s",flush=True)
            continue
        error=payload.get("error") or {}
        if error.get("code") in {"maxlag","ratelimited"}:
            if attempt==MAX_RETRIES-1:
                raise RuntimeError(f"Wikipedia API {error.get('code')}: {error.get('info','')}")
            delay=_backoff(attempt,retry_after,error.get("lag"))
            _defer_requests(delay)
            print(f"[wikipedia] {error.get('code')}; aguardando {delay:.0f}s antes de tentar novamente",flush=True)
            continue
        if error:
            raise RuntimeError(f"Wikipedia API {error.get('code','erro')}: {error.get('info','')}")
        return payload
    raise RuntimeError("Wikipedia API: número máximo de tentativas atingido")

def search_titles(query:str,limit:int=10)->list[str]:
    data=_get({"action":"query","list":"search","srsearch":query,"srlimit":limit})
    return [x.get("title","") for x in data.get("query",{}).get("search",[]) if x.get("title")]

def page_extract(title:str)->str:
    data=_get({"action":"query","prop":"extracts","explaintext":1,"titles":title,"redirects":1})
    pages=data.get("query",{}).get("pages",[])
    return pages[0].get("extract","") if pages else ""

def download_topic(query:str,out_dir:Path|str,max_pages:int=10,delay:float=0.2)->list[Path]:
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); created=[]
    for title in search_titles(query,max_pages):
        text=page_extract(title)
        if not text.strip(): continue
        safe="".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip().replace(" ","_")[:80]
        path=out/f"{safe}.txt"; path.write_text(text,encoding="utf-8"); created.append(path); time.sleep(delay)
    return created

def download_categories(categories:list[str],out_dir:Path|str,pages_per_category:int=5)->list[Path]:
    out=Path(out_dir); created=[]
    for category in categories:
        query="incategory:"+category.replace(" ","_")
        created.extend(download_topic(query,out,pages_per_category))
    return created
