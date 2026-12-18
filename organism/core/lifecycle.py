from __future__ import annotations
import json, math, random, time
from pathlib import Path
from dataclasses import asdict
from ..core.organism import OrganismFactory
from ..knowledge.corpus import Corpus
from ..knowledge.curriculum import DEFAULT_CURRICULUM
from ..knowledge.tokenizer import Tokenizer
from ..learning.replay import ReplayBuffer
from ..learning.trainer import Trainer, SequenceDataset, sequences
from ..cognition.evaluation import benchmark, save_report
from ..storage.checkpoints import CheckpointStore, Genome
from ..neural.model import OrganismModel

class Lifecycle:
    def __init__(self,root="runs",architecture=None):
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.curriculum_stages=DEFAULT_CURRICULUM; self.replay=ReplayBuffer(self.root/"replay")
    def genesis(self,corpus_paths):
        tokenizer=Tokenizer(); corpus=Corpus.load(corpus_paths,tokenizer); docs=[d.text for d in corpus.documents]; tokenizer.grow(docs,100000)
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,{"stage":"genesis"}); self.replay.add(corpus,"genesis"); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _empty_tokenizer(self): return Tokenizer()
    def _replay_corpus(self,base:Corpus,limit=2000):
        docs=self.replay.sample(limit); combined=Corpus(self.root/"knowledge"); combined.documents=base.documents.copy(); existing={d.digest for d in combined.documents}
        for d in docs:
            if d.digest not in existing: combined.documents.append(d); existing.add(d.digest)
        return combined
    def cycle(self,parent_id,corpus_paths,steps=100,max_new_vocab=2000,create_child=True):
        parent_model,parent_genome,parent_tokenizer,_=self.store.load_generation(parent_id); new_corpus=Corpus.load(corpus_paths,parent_tokenizer); self.replay.add(new_corpus,"cycle"); corpus=self._replay_corpus(new_corpus,max(500,len(new_corpus.documents)*4)); added=parent_tokenizer.grow([d.text for d in corpus.documents],max_new_vocab)
        architecture=dict(parent_genome.architecture); architecture["vocab_size"]=len(parent_tokenizer.vocab)
        if added:
            model=OrganismModel(**architecture); model.load_state_dict(parent_model.state_dict(),strict=False)
        else: model=parent_model
        genome=Genome(self._new_id(),parent_id,parent_genome.generation+1 if create_child else parent_genome.generation,architecture,parent_tokenizer.revision,parent_genome.datasets+[str(x) for x in corpus_paths],parent_genome.mutations.copy())
        trainer=Trainer(model); domain_metrics={}
        for stage in self.curriculum_stages:
            stage_items=sequences(corpus,parent_tokenizer,model.config.max_seq_len,stage.domains)
            if not stage_items: continue
            data=SequenceDataset(stage_items,model.config.max_seq_len); history=[]
            for _ in range(max(1,steps//20)):
                history.append(trainer.train_epoch(data,batch_size=8,max_batches=max(1,min(steps//10,20))))
            domain_metrics[stage.name]={"train_loss":sum(history)/len(history),"sequences":len(stage_items)}
        replay_items=sequences(corpus,parent_tokenizer,model.config.max_seq_len); eval_data=SequenceDataset(replay_items[:max(20,len(replay_items)//20)],model.config.max_seq_len); eval_loss=trainer.evaluate(eval_data,batch_size=8,max_batches=5)
        metrics={"train_loss":sum(v["train_loss"] for v in domain_metrics.values())/max(len(domain_metrics),1),"eval_loss":eval_loss,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"corpus_documents":len(corpus),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"parent":parent_id}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,metrics); save_report(self.root/f"report-{genome.organism_id}.json",metrics); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,_=self.store.load_generation(parent_id); corpus=Corpus(self.root/"replay"); corpus.documents=self.replay.sample(2000); data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len); trainer=Trainer(model); history=[trainer.train_epoch(data,batch_size=8,max_batches=max(1,steps//10)) for _ in range(max(1,steps//20))]; metrics={"maturation_loss":sum(history)/len(history),"parameters":model.parameter_count()}; self.store.save_generation(model,genome,tokenizer,trainer.optimizer,trainer.scheduler,metrics); return model,genome,metrics
    def grow(self,parent_id,mutation): return self.factory.evolve(parent_id,mutation)
    def evolve_cycles(self,data_paths,cycles=3,steps=100,grow_every=1):
        model,genome,tokenizer=self.genesis(data_paths); results=[{"id":genome.organism_id,"generation":0,"parameters":model.parameter_count()}]
        for i in range(cycles):
            model,genome,metrics=self.cycle(genome.organism_id,data_paths,steps=steps)
            results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if grow_every and (i+1)%grow_every==0 and i+1<cycles:
                model,genome,tokenizer=self.grow(genome.organism_id,{"mode":"layers","delta":1})
                results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":model.parameter_count(),"stage":"grown"})
        return results
