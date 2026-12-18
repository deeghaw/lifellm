from __future__ import annotations
import argparse, json
from organism.core.lifecycle import Lifecycle
from organism.evolution.engine import run_generations
from organism.knowledge.wikipedia import download_topic
from organism.cognition.dialogue import chat

def main():
    p=argparse.ArgumentParser(description="ORGANISM development platform"); sub=p.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("genesis"); g.add_argument("--data",nargs="+",required=True); g.add_argument("--out",default="runs/organism"); g.add_argument("--steps",type=int,default=100)
    c=sub.add_parser("cycle"); c.add_argument("--parent",required=True); c.add_argument("--data",nargs="+",required=True); c.add_argument("--out",default="runs/organism"); c.add_argument("--steps",type=int,default=100)
    gr=sub.add_parser("grow"); gr.add_argument("--parent",required=True); gr.add_argument("--out",default="runs/organism"); gr.add_argument("--layers",type=int,default=1)
    ch=sub.add_parser("chat"); ch.add_argument("--checkpoint",required=True); ch.add_argument("--message",required=True)
    e=sub.add_parser("evolve"); e.add_argument("--data",nargs="+",required=True); e.add_argument("--out",default="runs/organism"); e.add_argument("--cycles",type=int,default=3); e.add_argument("--steps",type=int,default=100); e.add_argument("--grow-every",type=int,default=1)
    w=sub.add_parser("wikipedia"); w.add_argument("--query",required=True); w.add_argument("--out",default="data/wikipedia"); w.add_argument("--pages",type=int,default=5)
    a=p.parse_args()
    if a.cmd=="wikipedia": print(json.dumps({"files":[str(x) for x in download_topic(a.query,a.out,a.pages)]},ensure_ascii=False)); return
    if a.cmd=="chat": print(chat(a.checkpoint,a.message)); return
    if a.cmd=="evolve":
        lc=Lifecycle(a.out); results=lc.evolve_cycles(a.data,a.cycles,a.steps,a.grow_every); print(json.dumps(results,ensure_ascii=False)); return
    lc=Lifecycle(a.out)
    if a.cmd=="genesis":
        model,genome,tokenizer=lc.genesis(a.data); _,genome,metrics=lc.cycle(genome.organism_id,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="cycle": model,genome,metrics=lc.cycle(a.parent,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="grow": model,genome,tokenizer=lc.grow(a.parent,{"mode":"layers","delta":a.layers}); print(json.dumps({"id":genome.organism_id,"parent":genome.parent_id,"layers":model.config.n_layers},ensure_ascii=False))
if __name__=="__main__": main()
