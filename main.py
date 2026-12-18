from __future__ import annotations
import argparse, json
from pathlib import Path
from organism.core.lifecycle import Lifecycle
from organism.storage.checkpoints import CheckpointStore
from organism.cognition.dialogue import chat

def main():
    p=argparse.ArgumentParser(description="ORGANISM development platform"); sub=p.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("genesis"); g.add_argument("--data",nargs="+",required=True); g.add_argument("--out",default="runs/organism"); g.add_argument("--steps",type=int,default=100)
    c=sub.add_parser("cycle"); c.add_argument("--parent",required=True); c.add_argument("--data",nargs="+",required=True); c.add_argument("--out",default="runs/organism"); c.add_argument("--steps",type=int,default=100)
    gr=sub.add_parser("grow"); gr.add_argument("--parent",required=True); gr.add_argument("--out",default="runs/organism"); gr.add_argument("--layers",type=int,default=1)
    ch=sub.add_parser("chat"); ch.add_argument("--checkpoint",required=True); ch.add_argument("--message",required=True)
    a=p.parse_args(); lc=Lifecycle(a.out if hasattr(a,"out") else "runs/organism")
    if a.cmd=="genesis":
        model,genome,tokenizer=lc.genesis(a.data); _,genome,metrics=lc.cycle(genome.organism_id,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="cycle": model,genome,metrics=lc.cycle(a.parent,a.data,a.steps); print(json.dumps({"id":genome.organism_id,"metrics":metrics},ensure_ascii=False))
    elif a.cmd=="grow": model,genome,tokenizer=lc.grow(a.parent,{"mode":"layers","delta":a.layers}); print(json.dumps({"id":genome.organism_id,"parent":genome.parent_id,"layers":model.config.n_layers},ensure_ascii=False))
    elif a.cmd=="chat": print(chat(a.checkpoint,a.message))
if __name__=="__main__": main()
