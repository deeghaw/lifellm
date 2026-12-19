from __future__ import annotations
import json, os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import torch
from ..neural.model import OrganismModel
from ..knowledge.tokenizer import Tokenizer

@dataclass
class Genome:
    organism_id: str; parent_id: str|None; generation:int; architecture:dict[str,Any]
    tokenizer_revision:str; datasets:list[str]=field(default_factory=list); mutations:list[str]=field(default_factory=list)
    metrics:dict[str,Any]=field(default_factory=dict)
    def save(self,path:Path): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(asdict(self),ensure_ascii=False,indent=2),encoding="utf-8")
    @classmethod
    def load(cls,path:Path): return cls(**json.loads(path.read_text(encoding="utf-8")))

class CheckpointStore:
    def __init__(self,root:Path): self.root=root; self.index_path=root/"registry.json"; self.registry=self._load_registry()
    def _load_registry(self):
        if self.index_path.exists(): return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {"organisms":{},"lineage":[]}
    def _save_registry(self): self.index_path.parent.mkdir(parents=True,exist_ok=True); self.index_path.write_text(json.dumps(self.registry,ensure_ascii=False,indent=2),encoding="utf-8")
    def save_generation(self,organism:OrganismModel,genome:Genome,tokenizer:Tokenizer,optimizer:torch.optim.Optimizer|None=None,scheduler:torch.optim.lr_scheduler._LRScheduler|None=None,extra:dict|None=None,training_step:int=0)->Path:
        directory=self.root/genome.organism_id
        model_path=directory/"model.pt"
        if model_path.exists():
            raise FileExistsError(f"Checkpoint imutavel ja existe: {genome.organism_id}")
        directory.mkdir(parents=True,exist_ok=True)
        temp=model_path.with_suffix(".tmp"); torch.save({"state_dict":organism.state_dict(),"config":organism.config},temp); os.replace(temp,model_path)
        if extra:
            for key,value in extra.items():
                if key=="history" and isinstance(value,list): genome.metrics.setdefault("history",[]).extend(value)
                else: genome.metrics[key]=value
        genome.save(directory/"genome.json"); tokenizer.save(directory/"tokenizer.json")
        if optimizer and scheduler: torch.save({"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"step":training_step},directory/"training.pt")
        self.registry.setdefault("organisms",{})[genome.organism_id]={"generation":genome.generation,"parent":genome.parent_id,"path":str(directory),"parameters":organism.parameter_count()}
        self.registry.setdefault("lineage",[]).append({"id":genome.organism_id,"parent_id":genome.parent_id,"generation":genome.generation})
        self._save_registry()
        return directory
    def load_generation(self,organism_id:str,device:str|torch.device="cpu")->tuple[OrganismModel,Genome,Tokenizer,dict|None]:
        d=self.root/organism_id; genome=Genome.load(d/"genome.json"); tokenizer=Tokenizer.load(d/"tokenizer.json"); model=OrganismModel(**genome.architecture); blob=torch.load(d/"model.pt",map_location=device,weights_only=False); model.load_state_dict(blob["state_dict"]); model.to(device); training=torch.load(d/"training.pt",map_location=device,weights_only=False) if (d/"training.pt").exists() else None; return model,genome,tokenizer,training
