from __future__ import annotations
from pathlib import Path
from ..knowledge.tokenizer import Tokenizer
from ..storage.checkpoints import CheckpointStore

def chat(checkpoint_id:str,message:str,device="cpu")->str:
    model,genome,tokenizer,_=CheckpointStore(Path("runs/organism/checkpoints")).load_generation(checkpoint_id,device); model.to(device).eval()
    ids=tokenizer.encode(message); output=model.generate(ids,max_new=64,temperature=0.7,top_k=20,top_p=0.9); return tokenizer.decode(output)
