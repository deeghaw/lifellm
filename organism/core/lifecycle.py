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
    def __init__(self,root="runs",architecture=None,max_layers=64,max_d_model=512):
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.max_layers=max_layers; self.max_d_model=max_d_model; self.curriculum_stages=DEFAULT_CURRICULUM; self.replay=ReplayBuffer(self.root/"replay"); self.state_path=self.root/"current.json"; self.feeder=None; self.wiki_per_cycle=20; self.wiki_growth=0
    def attach_dump(self,dump_path,corpus_dir=None,per_cycle=20,growth=0):
        from ..knowledge.wikidump import DumpFeeder
        corpus_dir=corpus_dir or Path("data/wikipedia"); self.feeder=DumpFeeder(dump_path,corpus_dir,self.root/"wiki_work"); self.wiki_per_cycle=per_cycle; self.wiki_growth=growth; return self.feeder
    def genesis(self,corpus_paths):
        tokenizer=Tokenizer(); corpus=Corpus.load(corpus_paths,tokenizer); docs=[d.text for d in corpus.documents]; tokenizer.grow(docs,100000); tokenizer.grow_characters(docs); tokenizer.grow_ngrams(docs,1000)
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,{"stage":"genesis"}); self.replay.add(corpus,"genesis"); self._set_current(genome.organism_id); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _set_current(self,organism_id:str): self.state_path.write_text(json.dumps({"current":organism_id}),encoding="utf-8")
    def current_id(self)->str|None:
        if not self.state_path.exists(): return None
        return json.loads(self.state_path.read_text(encoding="utf-8")).get("current")
    def _empty_tokenizer(self): return Tokenizer()
    def _replay_corpus(self,base:Corpus,limit=2000):
        docs=self.replay.sample(limit); combined=Corpus(self.root/"knowledge"); combined.documents=base.documents.copy(); existing={d.digest for d in combined.documents}
        for d in docs:
            if d.digest not in existing: combined.documents.append(d); existing.add(d.digest)
        return combined
    def cycle(self,parent_id,corpus_paths,steps=100,max_new_vocab=2000,create_child=True):
        parent_model,parent_genome,parent_tokenizer,_=self.store.load_generation(parent_id)
        paths=list(corpus_paths)
        if self.feeder is not None:
            n=max(1,self.wiki_per_cycle+int(self.wiki_growth*parent_genome.generation))
            paths+=self.feeder.feed(n)
        new_corpus=Corpus.load(paths,parent_tokenizer); self.replay.add(new_corpus,"cycle"); corpus=self._replay_corpus(new_corpus,max(500,len(new_corpus.documents)*4)); doc_texts=[d.text for d in corpus.documents]; added=parent_tokenizer.grow(doc_texts,max_new_vocab); added+=parent_tokenizer.grow_characters(doc_texts); added+=parent_tokenizer.grow_ngrams(doc_texts,500)
        architecture=dict(parent_genome.architecture); architecture["vocab_size"]=len(parent_tokenizer.vocab)
        if added:
            old_vocab=parent_model.config.vocab_size
            model=OrganismModel(**architecture)
            state=parent_model.state_dict(); own=model.state_dict()
            for key in own:
                if key in state and own[key].shape==state[key].shape: own[key].copy_(state[key])
            for key in ("embed.weight","head.weight"):
                if key in own and key in state:
                    rows=min(old_vocab,state[key].shape[0])
                    own[key][:rows].copy_(state[key][:rows])
            model.load_state_dict(own)
        else: model=parent_model
        genome=Genome(parent_genome.organism_id,None,parent_genome.generation+1 if create_child else parent_genome.generation,architecture,parent_tokenizer.revision,parent_genome.datasets+[str(x) for x in corpus_paths],parent_genome.mutations.copy())
        trainer=Trainer(model); domain_metrics={}
        for stage in self.curriculum_stages:
            stage_items=sequences(corpus,parent_tokenizer,model.config.max_seq_len,stage.domains)
            if not stage_items: continue
            data=SequenceDataset(stage_items,model.config.max_seq_len); history=[]
            for _ in range(max(1,steps//20)):
                history.append(trainer.train_epoch(data,batch_size=8,max_batches=max(1,min(steps//10,20))))
            domain_metrics[stage.name]={"train_loss":sum(history)/len(history),"sequences":len(stage_items)}
        replay_items=sequences(corpus,parent_tokenizer,model.config.max_seq_len); eval_data=SequenceDataset(replay_items[:max(20,len(replay_items)//20)],model.config.max_seq_len); eval_loss=trainer.evaluate(eval_data,batch_size=8,max_batches=5)
        metrics={"train_loss":sum(v["train_loss"] for v in domain_metrics.values())/max(len(domain_metrics),1),"eval_loss":eval_loss,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"corpus_documents":len(corpus),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"round":genome.generation}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,metrics); save_report(self.root/f"report-{genome.organism_id}.json",metrics); self._set_current(genome.organism_id); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,_=self.store.load_generation(parent_id); corpus=Corpus(self.root/"replay"); corpus.documents=self.replay.sample(2000); data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len); trainer=Trainer(model); history=[trainer.train_epoch(data,batch_size=8,max_batches=max(1,steps//10)) for _ in range(max(1,steps//20))]; metrics={"maturation_loss":sum(history)/len(history),"parameters":model.parameter_count(),"generation":genome.generation,"round":genome.generation}; genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,tokenizer,trainer.optimizer,trainer.scheduler,metrics); return model,genome,metrics
    def grow(self,parent_id,mutation):
        model,genome,tokenizer=self.factory.evolve(parent_id,mutation); self._set_current(genome.organism_id); return model,genome,tokenizer
    def grow_current(self,mutation=None):
        current=self.current_id()
        if current is None: raise RuntimeError("Nenhum organismo atual. Execute genesis primeiro.")
        model,genome,tokenizer,_=self.store.load_generation(current)
        mutation=mutation or {"mode":"layers","delta":1}
        arch=dict(genome.architecture); mode=mutation.get("mode","layers")
        if mode=="layers": arch["n_layers"]=min(arch.get("n_layers",1)+int(mutation.get("delta",1)),mutation.get("max_layers",self.max_layers))
        elif mode=="heads": arch["n_heads"]=min(arch.get("n_heads",1)+1,max(1,arch.get("d_model",64)//16))
        elif mode=="width": arch["d_model"]=min(arch.get("d_model",64)+int(mutation.get("delta",16)),mutation.get("max_d_model",self.max_d_model)); arch["d_ff"]=arch["d_model"]*4
        arch["vocab_size"]=len(tokenizer.vocab)
        grown=OrganismModel(**arch); old=model.state_dict(); new=grown.state_dict()
        for key in new:
            if key in old and new[key].shape==old[key].shape: new[key].copy_(old[key])
        grown.load_state_dict(new)
        genome.generation+=1; genome.architecture=arch; genome.mutations.append(mode); genome.metrics.setdefault("history",[]).append({"stage":"grown","parameters":grown.parameter_count(),"generation":genome.generation}); self.store.save_generation(grown,genome,tokenizer,{"stage":"grown","parameters":grown.parameter_count()}); self._set_current(genome.organism_id); return grown,genome,tokenizer
    def evolve_cycles(self,data_paths,cycles=3,steps=100,grow_every=1):
        model,genome,tokenizer=self.genesis(data_paths); results=[{"id":genome.organism_id,"generation":0,"parameters":model.parameter_count()}]
        for i in range(cycles):
            model,genome,metrics=self.cycle(genome.organism_id,data_paths,steps=steps)
            results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if grow_every and (i+1)%grow_every==0 and i+1<cycles:
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1})
                results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":model.parameter_count(),"stage":"grown"})
        return results
    def continuous(self,data_paths,steps=100,grow_every=1,max_cycles=None):
        current=self.current_id()
        if current is None:
            model,genome,tokenizer=self.genesis(data_paths); current=genome.organism_id
        results=[]; i=0
        while max_cycles is None or i<max_cycles:
            model,genome,metrics=self.cycle(current,data_paths,steps=steps); current=genome.organism_id
            results.append({"id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1}); current=genome.organism_id
                results.append({"id":current,"generation":genome.generation,"parameters":model.parameter_count(),"stage":"grown"})
            i+=1
        return results
    def develop(self,data_paths,steps=100,mature_steps=50,grow_every=3,max_cycles=None):
        current=self.current_id()
        if current is None:
            model,genome,tokenizer=self.genesis(data_paths); current=genome.organism_id
        results=[]; i=0
        while max_cycles is None or i<max_cycles:
            model,genome,metrics=self.cycle(current,data_paths,steps=steps); current=genome.organism_id
            results.append({"stage":"train","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            model,genome,metrics=self.mature(current,steps=mature_steps); current=genome.organism_id
            results.append({"stage":"mature","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"maturation_loss":metrics["maturation_loss"]})
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1}); current=genome.organism_id
                results.append({"stage":"grow","id":current,"generation":genome.generation,"parameters":model.parameter_count()})
            i+=1
        return results
