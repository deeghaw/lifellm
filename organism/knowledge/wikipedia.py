from __future__ import annotations
import json, urllib.parse, urllib.request
from pathlib import Path
import time

USER_AGENT="ORGANISM-Research/0.1 (educational experiment; contact: local)"
API="https://pt.wikipedia.org/w/api.php"

def _get(params:dict,timeout:int=30)->dict:
    params={**params,"format":"json","formatversion":"2"}
    url=API+"?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={"User-Agent":USER_AGENT})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))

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
