from __future__ import annotations
from pathlib import Path
import json, time
from dataclasses import asdict
from ..core.organism import OrganismFactory
from ..knowledge.corpus import Corpus
from ..learning.trainer import Trainer, SequenceDataset, sequences
from ..cognition.evaluation import benchmark, save_report
from ..storage.checkpoints import CheckpointStore

class Lifecycle:
    def __init__(self,root="runs",architecture=None):
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}
    def genesis(self,corpus_paths):
        corpus=Corpus.load(corpus_paths,self._empty_tokenizer()); docs=[d.text for d in corpus.documents]
        model,genome,tokenizer=self.factory.genesis(self.architecture,docs); self._corpus=corpus; return model,genome,tokenizer
    def _empty_tokenizer(self):
        from ..knowledge.tokenizer import Tokenizer; return Tokenizer()
    def cycle(self,parent_id,corpus_paths,steps=100,max_new_vocab=2000):
        model,genome,tokenizer,_=self.store.load_generation(parent_id); corpus=Corpus.load(corpus_paths,tokenizer); added=tokenizer.grow([d.text for d in corpus.documents],max_new_vocab)
        if added:
            architecture = genome.architecture if isinstance(genome.architecture, dict) else asdict(genome.architecture)
            architecture = {**architecture, "vocab_size": len(tokenizer.vocab)}
            previous_state = self._compatible_state(parent_id)
            model = type(model)(**architecture)
            model.load_state_dict(previous_state, strict=False)
            genome.architecture = asdict(model.config)
        data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len); trainer=Trainer(model); history=[]
        for epoch in range(max(1,steps//10)):
            history.append(trainer.train_epoch(data,batch_size=8,max_batches=max(1,steps//10)))
        eval_loss=trainer.evaluate(data,batch_size=8,max_batches=5); metrics={"train_loss":sum(history)/len(history),"eval_loss":eval_loss,"vocab_size":len(tokenizer.vocab),"parameters":model.parameter_count(),"corpus_documents":len(corpus),"new_tokens":added}; metrics.update(benchmark(model,tokenizer,trainer.device)); self.store.save_generation(model,genome,tokenizer,trainer.optimizer,trainer.scheduler,metrics); save_report(self.root/f"report-{genome.organism_id}.json",metrics); return model,genome,metrics
    def _compatible_state(self,parent_id):
        model,_,_,_=self.store.load_generation(parent_id,"cpu"); return model.state_dict()
    def grow(self,parent_id,mutation): return self.factory.evolve(parent_id,mutation)
