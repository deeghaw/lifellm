from __future__ import annotations
import copy, uuid
from ..knowledge.tokenizer import Tokenizer
from ..neural.model import OrganismModel
from ..storage.checkpoints import CheckpointStore, Genome

class OrganismFactory:
    def __init__(self,store:CheckpointStore): self.store=store
    def genesis(self,architecture:dict,vocabulary_documents:list[str]|None=None)->tuple[OrganismModel,Genome,Tokenizer]:
        tokenizer=Tokenizer(); vocab_docs=vocabulary_documents or ["<pad> <bos> <eos> <unk> <wb>"]; tokenizer.grow(vocab_docs,100000); tokenizer.grow_characters(vocab_docs); tokenizer.grow_ngrams(vocab_docs,1000); architecture={**architecture,"vocab_size":len(tokenizer.vocab)}
        model=OrganismModel(**architecture); genome=Genome(uuid.uuid4().hex[:12],None,0,architecture,tokenizer.revision); self.store.save_generation(model,genome,tokenizer,extra={"stage":"genesis"}); return model,genome,tokenizer
    def evolve(self,parent_id:str,mutation:dict)->tuple[OrganismModel,Genome,Tokenizer]:
        """Build an identity-preserving layer candidate without lifecycle gating."""
        model,genome,tokenizer,_=self.store.load_generation(parent_id)
        arch=copy.deepcopy(genome.architecture); mutation=mutation.copy(); mode=mutation.pop("mode","layers")
        if mode!="layers":
            raise ValueError("A evolucao estrutural segura aceita apenas camadas residuais.")
        old_layers=arch["n_layers"]
        arch["n_layers"]=min(old_layers+int(mutation.get("delta",1)),mutation.get("max_layers",12))
        if arch["n_layers"]<=old_layers:
            raise ValueError("O limite configurado nao permite adicionar uma camada.")
        arch["vocab_size"]=len(tokenizer.vocab); child=OrganismModel(**arch)
        old_state=model.state_dict(); child_state=child.state_dict()
        for key in child_state:
            if key in old_state and child_state[key].shape==old_state[key].shape:
                child_state[key].copy_(old_state[key])
        child.load_state_dict(child_state)
        for layer_index in range(old_layers,arch["n_layers"]):
            OrganismModel.initialize_identity_block(child.blocks[layer_index])
        child_id=uuid.uuid4().hex[:12]; child_genome=Genome(child_id,parent_id,genome.generation+1,arch,tokenizer.revision,genome.datasets.copy(),genome.mutations+[mode])
        self.store.save_generation(child,child_genome,tokenizer,extra={"stage":"structural_candidate","inherited_parameters":True}); return child,child_genome,tokenizer
