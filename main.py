from __future__ import annotations
import argparse, json
from pathlib import Path
from organism.core.lifecycle import Lifecycle
from organism.core.paths import default_output_dir
from organism.core.runlock import TrainingRunLock
from organism.evolution.engine import run_generations
from organism.knowledge.wikipedia import download_topic
from organism.knowledge.wikidump import download_dump, DEFAULT_DUMP_URL
from organism.cognition.dialogue import chat

def main():
    p=argparse.ArgumentParser(description="ORGANISM development platform"); sub=p.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("genesis"); g.add_argument("--data",nargs="+",required=True); g.add_argument("--out",default=None); g.add_argument("--steps",type=int,default=100)
    c=sub.add_parser("cycle"); c.add_argument("--parent",default=None); c.add_argument("--data",nargs="+",required=True); c.add_argument("--out",default=None); c.add_argument("--steps",type=int,default=100)
    gr=sub.add_parser("grow"); gr.add_argument("--out",default=None); gr.add_argument("--layers",type=int,default=1); gr.add_argument("--mode",choices=["layers","moe","experts","ffn","dmodel"],default="moe"); gr.add_argument("--delta",type=int,default=1); gr.add_argument("--repeat",type=int,default=2)
    ch=sub.add_parser("chat"); ch.add_argument("--checkpoint",required=True); ch.add_argument("--message",required=True); ch.add_argument("--out",default=None)
    e=sub.add_parser("evolve"); e.add_argument("--data",nargs="+",required=True); e.add_argument("--out",default=None); e.add_argument("--cycles",type=int,default=None); e.add_argument("--steps",type=int,default=100); e.add_argument("--grow-every",type=int,default=1); e.add_argument("--wiki-dump",default=None); e.add_argument("--wiki-per-cycle",type=int,default=20); e.add_argument("--wiki-growth",type=int,default=0); e.add_argument("--hf-dataset",default=None); e.add_argument("--hf-per-cycle",type=int,default=20); e.add_argument("--hf-growth",type=int,default=0); e.add_argument("--hf-config",default=None); e.add_argument("--hf-title-field",default=None); e.add_argument("--hf-dir",default="data/aurora"); e.add_argument("--epub-dir",default=None); e.add_argument("--epub-per-cycle",type=int,default=5); e.add_argument("--epub-growth",type=int,default=0); e.add_argument("--max-layers",type=int,default=64); e.add_argument("--max-d-model",type=int,default=512); e.add_argument("--max-d-ff",type=int,default=8192); e.add_argument("--replay-sample-size",type=int,default=2000); e.add_argument("--epoch-max-batches",type=int,default=None); e.add_argument("--growth-distill-batches",type=int,default=100); e.add_argument("--eval-docs-per-domain",type=int,default=512); e.add_argument("--grow-mode",choices=["layers","moe","experts","ffn","dmodel"],default="moe"); e.add_argument("--grow-delta",type=int,default=1); e.add_argument("--grow-repeat",type=int,default=2); e.add_argument("--grow-boost",type=float,default=3.0)
    e.add_argument("--content-order",nargs="+",choices=["foundation","semantics","reasoning","knowledge","programacao","infra_redes","livros","dialogue"],default=None); e.add_argument("--stop-file",default=None)
    d=sub.add_parser("develop"); d.add_argument("--data",nargs="+",required=True); d.add_argument("--out",default=None); d.add_argument("--steps",type=int,default=100); d.add_argument("--mature-steps",type=int,default=50); d.add_argument("--grow-every",type=int,default=3); d.add_argument("--cycles",type=int,default=None); d.add_argument("--max-layers",type=int,default=64); d.add_argument("--max-d-model",type=int,default=512); d.add_argument("--max-d-ff",type=int,default=8192); d.add_argument("--replay-sample-size",type=int,default=2000); d.add_argument("--epoch-max-batches",type=int,default=None); d.add_argument("--growth-distill-batches",type=int,default=100); d.add_argument("--eval-docs-per-domain",type=int,default=512); d.add_argument("--grow-mode",choices=["layers","moe","experts","ffn","dmodel"],default="moe"); d.add_argument("--grow-delta",type=int,default=1); d.add_argument("--grow-repeat",type=int,default=2); d.add_argument("--grow-boost",type=float,default=3.0); d.add_argument("--max-new-vocab",type=int,default=256); d.add_argument("--max-new-ngrams",type=int,default=64); d.add_argument("--stop-file",default=None); d.add_argument("--wiki-dump",default=None); d.add_argument("--wiki-per-cycle",type=int,default=20); d.add_argument("--wiki-growth",type=int,default=0); d.add_argument("--wiki-topics",nargs="*",default=[]); d.add_argument("--wiki-topic-per-cycle",type=int,default=4); d.add_argument("--technical-per-cycle",type=int,default=4); d.add_argument("--no-technical-sources",action="store_true"); d.add_argument("--hf-dataset",nargs="+",default=[]); d.add_argument("--hf-per-cycle",type=int,default=20); d.add_argument("--hf-growth",type=int,default=0); d.add_argument("--hf-config",default=None); d.add_argument("--hf-title-field",default=None); d.add_argument("--hf-dir",default="data/aurora"); d.add_argument("--epub-dir",default=None); d.add_argument("--epub-per-cycle",type=int,default=1); d.add_argument("--epub-growth",type=int,default=0)
    d.add_argument("--content-order",nargs="+",choices=["foundation","semantics","reasoning","knowledge","programacao","infra_redes","livros","dialogue"],default=None)
    w=sub.add_parser("wikipedia"); w.add_argument("--query",required=True); w.add_argument("--out",default="data/wikipedia"); w.add_argument("--pages",type=int,default=5)
    fd=sub.add_parser("fetch-dump"); fd.add_argument("--url",default=DEFAULT_DUMP_URL); fd.add_argument("--out",default="data/dumps")
    cu=sub.add_parser("current"); cu.add_argument("--out",default=None)
    a=p.parse_args()
    if getattr(a,"out",None) is None: a.out=str(default_output_dir())
    if a.cmd=="fetch-dump":
        dest=Path(a.out)/Path(a.url).name; print(json.dumps({"file":str(download_dump(a.url,dest))},ensure_ascii=False)); return
    if a.cmd=="wikipedia": print(json.dumps({"files":[str(x) for x in download_topic(a.query,a.out,a.pages)]},ensure_ascii=False)); return
    if a.cmd=="current": print(Lifecycle(a.out).current_id() or ""); return
    if a.cmd=="chat": print(chat(a.checkpoint,a.message,root=a.out)); return
    def _lc():
        lc=Lifecycle(a.out,max_layers=getattr(a,"max_layers",64),max_d_model=getattr(a,"max_d_model",512),max_d_ff=getattr(a,"max_d_ff",8192),replay_sample_size=getattr(a,"replay_sample_size",2000),growth_distill_batches=getattr(a,"growth_distill_batches",100),epoch_max_batches=getattr(a,"epoch_max_batches",None),eval_docs_per_domain=getattr(a,"eval_docs_per_domain",512),curriculum_order=getattr(a,"content_order",None))
        if getattr(a,"wiki_dump",None):
            src=a.wiki_dump
            if src.startswith("http"):
                src=str(download_dump(src,Path("data/dumps")/Path(src.split("?")[0]).name))
            lc.attach_dump(src,Path("data/wikipedia"),a.wiki_per_cycle,a.wiki_growth)
        if getattr(a,"epub_dir",None): lc.attach_epub(a.epub_dir,Path("data/livros"),a.epub_per_cycle,a.epub_growth)
        hf_datasets=getattr(a,"hf_dataset",None) or []
        if isinstance(hf_datasets,str): hf_datasets=[hf_datasets]
        for repo_id in hf_datasets: lc.attach_hf(repo_id,Path(a.hf_dir),a.hf_per_cycle,a.hf_growth,title_field=a.hf_title_field,config=a.hf_config)
        if getattr(a,"wiki_topics",None): lc.attach_topics(a.wiki_topics,Path("data/wikipedia"),a.wiki_topic_per_cycle)
        if not getattr(a,"no_technical_sources",False): lc.attach_technical_docs(getattr(a,"technical_per_cycle",4),Path("data/curriculum"))
        return lc
    if a.cmd=="develop":
        try:
            with TrainingRunLock(a.out):
                lc=_lc(); results=lc.develop(a.data,a.steps,a.mature_steps,a.grow_every,a.cycles,a.max_new_vocab,a.max_new_ngrams,a.stop_file,a.grow_mode,a.grow_delta,a.grow_repeat,a.grow_boost)
        except RuntimeError as exc: raise SystemExit(str(exc)) from exc
        print(json.dumps(results,ensure_ascii=False)); return
    if a.cmd=="evolve":
        try:
            with TrainingRunLock(a.out):
                lc=_lc()
                if a.cycles is None:
                    results=lc.continuous(a.data,a.steps,a.grow_every,None,a.grow_mode,a.grow_delta,a.grow_repeat,a.grow_boost,a.stop_file)
                else:
                    results=lc.evolve_cycles(a.data,a.cycles,a.steps,a.grow_every,a.grow_mode,a.grow_delta,a.grow_repeat,a.grow_boost)
        except RuntimeError as exc: raise SystemExit(str(exc)) from exc
        print(json.dumps(results,ensure_ascii=False)); return
    lc=Lifecycle(a.out)
    if a.cmd=="genesis":
        model,genome,tokenizer=lc.genesis(a.data); _,genome,metrics=lc.cycle(genome.organism_id,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="cycle":
        parent=a.parent or lc.current_id()
        if parent is None: raise SystemExit("Nenhum organismo atual. Execute genesis ou evolua primeiro.")
        model,genome,metrics=lc.cycle(parent,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"generation":genome.generation,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="grow":
        delta=a.layers if a.mode in {"layers","moe"} else a.delta
        mutation={"mode":a.mode,"delta":delta,"repeat":a.repeat}
        model,genome,tokenizer=lc.grow_current(mutation); print(json.dumps({"id":genome.organism_id,"generation":genome.generation,"layers":model.config.n_layers,"growth":lc.last_growth_result},ensure_ascii=False))
if __name__=="__main__": main()
