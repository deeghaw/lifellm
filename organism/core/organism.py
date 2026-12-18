from __future__ import annotations
import copy, uuid
from pathlib import Path
import torch
from ..knowledge.corpus import Corpus
from ..knowledge.tokenizer import Tokenizer
from ..neural.model import OrganismModel
from ..storage.checkpoints import CheckpointStore, Genome

class OrganismFactory:
    def __init__(self,store:CheckpointStore): self.store=store
    def genesis(self,architecture:dict,vocabulary_documents:list[str]|None=None)->tuple[OrganismModel,Genome,Tokenizer]:
        tokenizer=Tokenizer(); vocab_docs=vocabulary_documents or ["<pad> <bos> <eos> <unk> <wb>"]; tokenizer.grow(vocab_docs,100000); tokenizer.grow_characters(vocab_docs); tokenizer.grow_ngrams(vocab_docs,1000); architecture={**architecture,"vocab_size":len(tokenizer.vocab)}
        model=OrganismModel(**architecture); genome=Genome(uuid.uuid4().hex[:12],None,0,architecture,tokenizer.revision); d=self.store.save_generation(model,genome,tokenizer,{"stage":"genesis"}); return model,genome,tokenizer
    def evolve(self,parent_id:str,mutation:dict)->tuple[OrganismModel,Genome,Tokenizer]:
        model,genome,tokenizer,_=self.store.load_generation(parent_id)
        arch=copy.deepcopy(genome.architecture); mutation=mutation.copy(); mode=mutation.pop("mode","layers")
        if mode=="layers": arch["n_layers"]=min(arch["n_layers"]+int(mutation.get("delta",1)),mutation.get("max_layers",12))
        elif mode=="width": arch["d_model"]=min(arch["d_model"]+int(mutation.get("delta",16)),mutation.get("max_d_model",512)); arch["d_ff"]=arch["d_model"]*4
        elif mode=="heads": arch["n_heads"]=min(arch["n_heads"]+1,arch["d_model"]//16)
        arch["vocab_size"]=len(tokenizer.vocab); child=OrganismModel(**arch); child.load_state_dict(model.state_dict(),strict=False)
        child_id=uuid.uuid4().hex[:12]; child_genome=Genome(child_id,parent_id,genome.generation+1,arch,tokenizer.revision,genome.datasets.copy(),genome.mutations+[mode]); child_genome.metrics=copy.deepcopy(genome.metrics)
        self.store.save_generation(child,child_genome,tokenizer,{"stage":"evolved","inherited_parameters":True}); return child,child_genome,tokenizer
