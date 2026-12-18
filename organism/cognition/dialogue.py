from __future__ import annotations
from pathlib import Path
from ..storage.checkpoints import CheckpointStore

def chat(checkpoint_id:str,message:str,device="cpu",root="runs/organism")->str:
    model,genome,tokenizer,_=CheckpointStore(Path(root)/"checkpoints").load_generation(checkpoint_id,device); model.to(device).eval()
    ids=tokenizer.encode(message); output=model.generate(ids,max_new=64,temperature=0.7,top_k=20,top_p=0.9); return tokenizer.decode(output)
