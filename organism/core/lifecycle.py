from __future__ import annotations
import json
import torch
from pathlib import Path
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
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.device="cuda" if torch.cuda.is_available() else "cpu"; self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.max_layers=max_layers; self.max_d_model=max_d_model; self.curriculum_stages=DEFAULT_CURRICULUM; self.replay=ReplayBuffer(self.root/"replay"); self.state_path=self.root/"current.json"; self.feeders=[]
    def attach_dump(self,dump_path,corpus_dir=None,per_cycle=20,growth=0):
        from ..knowledge.wikidump import DumpFeeder
        corpus_dir=corpus_dir or Path("data/wikipedia"); feeder=DumpFeeder(dump_path,corpus_dir,self.root/"wiki_work"); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_epub(self,books_dir="data/578 Livros",corpus_dir=None,per_cycle=5,growth=0):
        from ..knowledge.epubforager import EpubFeeder
        corpus_dir=corpus_dir or Path("data/livros"); feeder=EpubFeeder(books_dir,corpus_dir,self.root/"epub_work"); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_hf(self,repo_id="Itau-Unibanco/Aurora-PT",corpus_dir=None,per_cycle=20,growth=0,split="train",text_field="text",title_field=None,config=None):
        from ..knowledge.hfforager import HFFeeder
        corpus_dir=corpus_dir or Path("data/aurora"); feeder=HFFeeder(repo_id,corpus_dir,self.root/"hf_work",split,text_field,title_field,config); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def genesis(self,corpus_paths):
        tokenizer=Tokenizer(); corpus=Corpus.load(corpus_paths,tokenizer); docs=[d.text for d in corpus.documents]; tokenizer.grow(docs,100000); tokenizer.grow_characters(docs); tokenizer.grow_ngrams(docs,1000)
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,{"stage":"genesis"}); self.replay.add(corpus,"genesis"); self._set_current(genome.organism_id); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _set_current(self,organism_id:str): self.state_path.write_text(json.dumps({"current":organism_id}),encoding="utf-8")
    def current_id(self)->str|None:
        if not self.state_path.exists(): return None
        return json.loads(self.state_path.read_text(encoding="utf-8")).get("current")
    def _replay_corpus(self,base:Corpus,limit=2000):
        docs=self.replay.sample(limit); combined=Corpus(self.root/"knowledge"); combined.documents=base.documents.copy(); existing={d.digest for d in combined.documents}
        for d in docs:
            if d.digest not in existing: combined.documents.append(d); existing.add(d.digest)
        return combined
    def cycle(self,parent_id,corpus_paths,steps=100,max_new_vocab=2000,create_child=True):
        parent_model,parent_genome,parent_tokenizer,parent_training=self.store.load_generation(parent_id,self.device)
        paths=list(corpus_paths)
        for feeder,per_cycle,growth in self.feeders:
            n=max(1,per_cycle+int(growth*parent_genome.generation))
            fed=feeder.feed(n)
            if fed: print(f"[feed] {len(fed)} arquivo(s), {n} itens — geracao {parent_genome.generation}",flush=True)
            paths+=fed
        new_corpus=Corpus.load(paths,parent_tokenizer); self.replay.add(new_corpus,"cycle"); corpus=self._replay_corpus(new_corpus,max(500,len(new_corpus.documents)*4))
        eval_docs=[d for d in corpus.documents if int(d.digest[:2],16)%10==0]
        train_docs=[d for d in corpus.documents if int(d.digest[:2],16)%10!=0]
        train_corpus=Corpus(self.root/"knowledge"); train_corpus.documents=train_docs
        eval_corpus=Corpus(self.root/"knowledge"); eval_corpus.documents=eval_docs
        doc_texts=[d.text for d in corpus.documents]; added=parent_tokenizer.grow(doc_texts,max_new_vocab); added+=parent_tokenizer.grow_characters(doc_texts); added+=parent_tokenizer.grow_ngrams(doc_texts,500)
        print(f"[cycle] {len(corpus)} docs ({len(eval_docs)} holdout) | +{added} tokens | vocab={len(parent_tokenizer.vocab)}",flush=True)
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
        trainer=Trainer(model); trainer.step=getattr(parent_training,"step",0) if isinstance(parent_training,dict) else 0
        if not added and isinstance(parent_training,dict) and "optimizer" in parent_training:
            try:
                trainer.optimizer.load_state_dict(parent_training["optimizer"]); trainer.scheduler.load_state_dict(parent_training["scheduler"])
            except Exception: pass
        domain_metrics={}
        for stage in self.curriculum_stages:
            stage_items=sequences(train_corpus,parent_tokenizer,model.config.max_seq_len,stage.domains)
            if len(stage_items)<8: continue
            data=SequenceDataset(stage_items,model.config.max_seq_len); history=[]
            weight=getattr(stage,"weight",1.0)
            for _ in range(max(1,int(steps//20*weight))):
                history.append(trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=max(1,min(int(steps//10*weight),40))))
            domain_metrics[stage.name]={"train_loss":sum(history)/len(history),"sequences":len(stage_items)}
            print(f"[train:{stage.name}] loss={domain_metrics[stage.name]['train_loss']:.4f} seqs={len(stage_items)}",flush=True)
        replay_items=sequences(eval_corpus,parent_tokenizer,model.config.max_seq_len); eval_data=SequenceDataset(replay_items,model.config.max_seq_len); eval_loss=trainer.evaluate(eval_data,batch_size=trainer.batch_size,max_batches=10) if replay_items else float("inf")
        print(f"[eval] loss={eval_loss:.4f} params={model.parameter_count()}",flush=True)
        metrics={"train_loss":sum(v["train_loss"] for v in domain_metrics.values())/max(len(domain_metrics),1),"eval_loss":eval_loss,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"corpus_documents":len(corpus),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"round":genome.generation}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,metrics); save_report(self.root/f"report-{genome.organism_id}.json",metrics); self._set_current(genome.organism_id); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,_=self.store.load_generation(parent_id,self.device); corpus=Corpus(self.root/"replay"); corpus.documents=self.replay.sample(2000); data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len); trainer=Trainer(model); history=[trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=max(1,steps//10)) for _ in range(max(1,steps//20))]; metrics={"maturation_loss":sum(history)/len(history),"parameters":model.parameter_count(),"generation":genome.generation,"round":genome.generation}; genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,tokenizer,trainer.optimizer,trainer.scheduler,metrics); return model,genome,metrics
    def grow(self,parent_id,mutation):
        model,genome,tokenizer=self.factory.evolve(parent_id,mutation); self._set_current(genome.organism_id); return model,genome,tokenizer
    def grow_current(self,mutation=None):
        current=self.current_id()
        if current is None: raise RuntimeError("Nenhum organismo atual. Execute genesis primeiro.")
        model,genome,tokenizer,_=self.store.load_generation(current,self.device)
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
            print(f"[genesis] id={current} params={model.parameter_count()} vocab={len(tokenizer.vocab)}",flush=True)
        results=[]; i=0
        while max_cycles is None or i<max_cycles:
            model,genome,metrics=self.cycle(current,data_paths,steps=steps); current=genome.organism_id
            print(f"[train] gen={genome.generation} eval_loss={metrics['eval_loss']:.4f} params={metrics['parameters']}",flush=True)
            results.append({"stage":"train","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            model,genome,metrics=self.mature(current,steps=mature_steps); current=genome.organism_id
            print(f"[mature] loss={metrics['maturation_loss']:.4f} gen={genome.generation}",flush=True)
            results.append({"stage":"mature","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"maturation_loss":metrics["maturation_loss"]})
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1}); current=genome.organism_id
                print(f"[grow] layers={model.config.n_layers} params={model.parameter_count()} gen={genome.generation}",flush=True)
                results.append({"stage":"grow","id":current,"generation":genome.generation,"parameters":model.parameter_count()})
            i+=1
        return results
