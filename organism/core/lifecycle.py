from __future__ import annotations
import json
import torch
from pathlib import Path
from ..core.organism import OrganismFactory
from ..knowledge.corpus import Corpus
from ..knowledge.curriculum import DEFAULT_CURRICULUM
from ..cognition.grounding import GroundedKnowledge
from ..knowledge.tokenizer import Tokenizer
from ..learning.replay import ReplayBuffer
from ..learning.trainer import Trainer, SequenceDataset, sequences
from ..cognition.evaluation import benchmark, save_report
from ..storage.checkpoints import CheckpointStore, Genome
from ..neural.model import OrganismModel

class Lifecycle:
    def __init__(self,root="runs",architecture=None,max_layers=64,max_d_model=512):
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.device="cuda" if torch.cuda.is_available() else "cpu"; self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.max_layers=max_layers; self.max_d_model=max_d_model; self.curriculum_stages=DEFAULT_CURRICULUM; self.replay=ReplayBuffer.load(self.root/"replay"); removed=self.replay.prune_legacy_dialogue(); self.state_path=self.root/"current.json"; self.feeders=[]
        if removed: print(f"[replay] removidos {removed} exemplos de dialogo legado com respostas incorretas",flush=True)
    def attach_dump(self,dump_path,corpus_dir=None,per_cycle=20,growth=0):
        from ..knowledge.wikidump import DumpFeeder
        corpus_dir=corpus_dir or Path("data/wikipedia"); feeder=DumpFeeder(dump_path,corpus_dir,self.root/"wiki_work"); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_epub(self,books_dir="data/578 Livros",corpus_dir=None,per_cycle=5,growth=0):
        from ..knowledge.epubforager import EpubFeeder
        corpus_dir=corpus_dir or Path("data/livros"); feeder=EpubFeeder(books_dir,corpus_dir,self.root/"epub_work"); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_hf(self,repo_id="Itau-Unibanco/Aurora-PT",corpus_dir=None,per_cycle=20,growth=0,split="train",text_field="text",title_field=None,config=None):
        from ..knowledge.hfforager import HFFeeder
        corpus_dir=corpus_dir or Path("data/aurora"); feeder=HFFeeder(repo_id,corpus_dir,self.root/"hf_work",split,text_field,title_field,config); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_topics(self,topics,corpus_dir=None,per_cycle=10):
        from ..knowledge.topicforager import WikipediaTopicFeeder
        corpus_dir=corpus_dir or Path("data/wikipedia"); feeder=WikipediaTopicFeeder(topics,corpus_dir,self.root/"topic_work"); self.feeders.append((feeder,per_cycle,0)); return feeder
    def attach_technical_docs(self,per_cycle=4,corpus_dir=Path("data/curriculum")):
        from ..knowledge.technicaldocs import TechnicalDocsFeeder
        feeder=TechnicalDocsFeeder(corpus_dir,self.root/"technical_work"); self.feeders.append((feeder,per_cycle,0)); return feeder
    def genesis(self,corpus_paths):
        print("[genesis] carregando corpus inicial...",flush=True)
        tokenizer=Tokenizer(); corpus=Corpus.load(corpus_paths,tokenizer); docs=[d.text for d in corpus.documents]; print(f"[genesis] {len(corpus)} documentos; construindo vocabulário...",flush=True); tokenizer.grow(docs,100000); tokenizer.grow_characters(docs); tokenizer.grow_ngrams(docs,1000)
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,{"stage":"genesis"}); self.replay.add(corpus,"genesis"); self._set_current(genome.organism_id); print(f"[genesis] id={genome.organism_id} params={model.parameter_count()} vocab={len(tokenizer.vocab)}",flush=True); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _set_current(self,organism_id:str): self.state_path.write_text(json.dumps({"current":organism_id}),encoding="utf-8")
    def current_id(self)->str|None:
        if not self.state_path.exists(): return None
        return json.loads(self.state_path.read_text(encoding="utf-8")).get("current")
    def _replay_corpus(self,base:Corpus,limit=2000):
        docs=self.replay.sample(limit); combined=Corpus(self.root/"knowledge"); combined.documents=base.documents.copy(); existing={d.content_digest for d in combined.documents}
        for d in docs:
            if d.content_digest not in existing: combined.documents.append(d); existing.add(d.content_digest)
        return combined
    def _restore_training(self,trainer,training,old_model,new_model):
        if not isinstance(training,dict) or "optimizer" not in training: return
        try:
            old_state=training["optimizer"]; new_state=trainer.optimizer.state_dict()
            old_parameters=dict(old_model.named_parameters()); new_parameters=dict(new_model.named_parameters())
            old_names=list(old_parameters); new_names=list(new_parameters)
            old_ids=[ident for group in old_state["param_groups"] for ident in group["params"]]
            new_ids=[ident for group in new_state["param_groups"] for ident in group["params"]]
            old_by_name=dict(zip(old_names,old_ids)); new_by_name=dict(zip(new_names,new_ids))
            for name,new_id in new_by_name.items():
                old_id=old_by_name.get(name)
                if old_id is None or old_id not in old_state["state"]: continue
                old_values=old_state["state"][old_id]; new_values={}
                parameter=new_parameters[name]
                for key,value in old_values.items():
                    if not isinstance(value,torch.Tensor) or value.ndim==0 or value.shape==parameter.shape:
                        new_values[key]=value
                    elif value.ndim==parameter.ndim and all(a<=b for a,b in zip(value.shape,parameter.shape)):
                        expanded=torch.zeros_like(parameter,dtype=value.dtype,device=value.device)
                        slices=tuple(slice(0,size) for size in value.shape); expanded[slices].copy_(value); new_values[key]=expanded
                new_state["state"][new_id]=new_values
            if old_state.get("param_groups"):
                for target,source in zip(new_state["param_groups"],old_state["param_groups"]):
                    target.update({k:v for k,v in source.items() if k!="params"})
            trainer.optimizer.load_state_dict(new_state)
            if "scheduler" in training: trainer.scheduler.load_state_dict(training["scheduler"])
            trainer.step=int(training.get("step",0))
        except (KeyError,ValueError,RuntimeError,TypeError) as exc:
            print(f"[train] optimizer reiniciado: {exc}",flush=True)
    def cycle(self,parent_id,corpus_paths,steps=100,max_new_vocab=256,max_new_ngrams=64,create_child=True):
        parent_model,parent_genome,parent_tokenizer,parent_training=self.store.load_generation(parent_id,self.device)
        paths=list(corpus_paths)
        for feeder,per_cycle,growth in self.feeders:
            n=max(1,per_cycle+int(growth*parent_genome.generation))
            fed=feeder.feed(n)
            if fed: print(f"[feed] {len(fed)} arquivo(s), {n} itens — geracao {parent_genome.generation}",flush=True)
            source_dir=getattr(feeder,"corpus_dir",None)
            if source_dir:
                paths.append(source_dir)
            else:
                paths.extend(fed)
        paths=list(dict.fromkeys(str(Path(path)) for path in paths))
        new_corpus=Corpus.load(paths,parent_tokenizer)
        import hashlib
        known={e.get("content_digest") or hashlib.sha256(e.get("text","").encode()).hexdigest() for e in self.replay.entries}
        new_docs=[d for d in new_corpus.documents if d.content_digest not in known]
        self.replay.add(new_corpus,"cycle"); corpus=self._replay_corpus(new_corpus,max(500,len(new_corpus.documents)*4))
        eval_docs=[d for d in corpus.documents if int(d.digest[:2],16)%10==0]
        train_docs=[d for d in corpus.documents if int(d.digest[:2],16)%10!=0]
        train_corpus=Corpus(self.root/"knowledge"); train_corpus.documents=train_docs
        eval_corpus=Corpus(self.root/"knowledge"); eval_corpus.documents=eval_docs
        doc_texts=[d.text for d in new_docs]; added=parent_tokenizer.grow(doc_texts,max_new_vocab); added+=parent_tokenizer.grow_characters(doc_texts); added+=parent_tokenizer.grow_ngrams(doc_texts,max_new_ngrams)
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
        trainer=Trainer(model); self._restore_training(trainer,parent_training,parent_model,model)
        domain_metrics={}
        encoded_cache={}
        for stage in self.curriculum_stages:
            stage_items=sequences(train_corpus,parent_tokenizer,model.config.max_seq_len,stage.domains,encoded_cache)
            if len(stage_items)<8: continue
            data=SequenceDataset(stage_items,model.config.max_seq_len); history=[]
            weight=getattr(stage,"weight",1.0)
            for _ in range(max(1,int(steps//20*weight))):
                history.append(trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=max(1,min(int(steps//10*weight),40))))
            domain_metrics[stage.name]={"train_loss":sum(history)/len(history),"sequences":len(stage_items)}
            if stage.name=="dialogue":
                holdout_items=sequences(eval_corpus,parent_tokenizer,model.config.max_seq_len,stage.domains,encoded_cache)
                if holdout_items:
                    holdout_data=SequenceDataset(holdout_items,model.config.max_seq_len)
                    domain_metrics[stage.name]["eval_loss"]=trainer.evaluate(holdout_data,batch_size=trainer.batch_size,max_batches=10)
                    domain_metrics[stage.name]["token_eval_loss"]=domain_metrics[stage.name]["eval_loss"]
            stage_log=f"[train:{stage.name}] loss={domain_metrics[stage.name]['train_loss']:.4f}"
            if stage.name=="dialogue": stage_log=f"[train:dialogue] token_loss={domain_metrics[stage.name]['train_loss']:.4f}"
            if "eval_loss" in domain_metrics[stage.name]: stage_log+=f" token_eval_loss={domain_metrics[stage.name]['eval_loss']:.4f}" if stage.name=="dialogue" else f" eval_loss={domain_metrics[stage.name]['eval_loss']:.4f}"
            print(f"{stage_log} seqs={len(stage_items)}",flush=True)
        grounded=GroundedKnowledge(Path(__file__).resolve().parents[2]); pair_train,pair_eval=grounded.split_semantic_pairs()
        if len(pair_train)>=2 and len(pair_eval)>=2:
            association_loss=trainer.train_semantic_pairs(pair_train,parent_tokenizer,epochs=6,batch_size=min(16,max(2,trainer.batch_size)),max_batches=12)
            association_eval=trainer.evaluate_semantic_pairs(pair_eval,parent_tokenizer)
            dialogue_metrics=domain_metrics.setdefault("dialogue",{"train_loss":float("inf"),"sequences":0})
            dialogue_metrics.update({"association_loss":association_loss,"association_eval_loss":association_eval["loss"],"association_top1":association_eval["top1"],"association_train_pairs":len(pair_train),"association_validation_pairs":association_eval["pairs"]})
            print(f"[meaning:dialogue] train_loss={association_loss:.4f} validation_loss={association_eval['loss']:.4f} top1={association_eval['top1']:.4f} train_pairs={len(pair_train)} validation_pairs={association_eval['pairs']}",flush=True)
        replay_items=sequences(eval_corpus,parent_tokenizer,model.config.max_seq_len); eval_data=SequenceDataset(replay_items,model.config.max_seq_len); eval_loss=trainer.evaluate(eval_data,batch_size=trainer.batch_size,max_batches=10) if replay_items else float("inf")
        print(f"[eval] loss={eval_loss:.4f} params={model.parameter_count()}",flush=True)
        metrics={"train_loss":sum(v["train_loss"] for v in domain_metrics.values())/max(len(domain_metrics),1),"eval_loss":eval_loss,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"corpus_documents":len(corpus),"new_documents":len(new_docs),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"round":genome.generation}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,metrics,training_step=trainer.step); save_report(self.root/f"report-{genome.organism_id}.json",metrics); self._set_current(genome.organism_id); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,training=self.store.load_generation(parent_id,self.device); corpus=Corpus(self.root/"replay"); corpus.documents=self.replay.sample_stratified(2000,{"dialogo":400,"programacao":400,"infra_redes":400}); corpus.documents=[d for d in corpus.documents if d.domain!="dialogo" or int(d.digest[:2],16)%10!=0]; data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len); trainer=Trainer(model); self._restore_training(trainer,training,model,model); history=[trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=max(1,steps//10)) for _ in range(max(1,steps//20))]; metrics={"maturation_loss":sum(history)/len(history),"parameters":model.parameter_count(),"generation":genome.generation,"round":genome.generation}
        grounded=GroundedKnowledge(Path(__file__).resolve().parents[2]); pair_train,pair_eval=grounded.split_semantic_pairs()
        if len(pair_train)>=2 and len(pair_eval)>=2:
            association_loss=trainer.train_semantic_pairs(pair_train,tokenizer,epochs=2,batch_size=min(16,max(2,trainer.batch_size)),max_batches=12); association_eval=trainer.evaluate_semantic_pairs(pair_eval,tokenizer)
            metrics.update({"association_loss":association_loss,"association_eval_loss":association_eval["loss"],"association_top1":association_eval["top1"],"association_validation_pairs":association_eval["pairs"]})
            print(f"[meaning:dialogue] stage=mature train_loss={association_loss:.4f} validation_loss={association_eval['loss']:.4f} top1={association_eval['top1']:.4f} train_pairs={len(pair_train)} validation_pairs={association_eval['pairs']}",flush=True)
        genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,tokenizer,trainer.optimizer,trainer.scheduler,metrics,training_step=trainer.step)
        report_path=self.root/f"report-{genome.organism_id}.json"
        if report_path.exists() and "association_top1" in metrics:
            report=json.loads(report_path.read_text(encoding="utf-8")); report.setdefault("domains",{}).setdefault("dialogue",{}).update({key:metrics[key] for key in ("association_loss","association_eval_loss","association_top1","association_validation_pairs")}); report["maturation_loss"]=metrics["maturation_loss"]; save_report(report_path,report)
        return model,genome,metrics
    def grow(self,parent_id,mutation):
        model,genome,tokenizer=self.factory.evolve(parent_id,mutation); self._set_current(genome.organism_id); return model,genome,tokenizer
    def grow_current(self,mutation=None):
        current=self.current_id()
        if current is None: raise RuntimeError("Nenhum organismo atual. Execute genesis primeiro.")
        model,genome,tokenizer,training=self.store.load_generation(current,self.device)
        mutation=mutation or {"mode":"layers","delta":1}
        arch=dict(genome.architecture); mode=mutation.get("mode","layers")
        if mode=="layers":
            current_layers=arch.get("n_layers",1); layer_limit=max(current_layers,int(mutation.get("max_layers",self.max_layers)))
            arch["n_layers"]=min(current_layers+int(mutation.get("delta",1)),layer_limit)
        elif mode=="heads": arch["n_heads"]=min(arch.get("n_heads",1)+1,max(1,arch.get("d_model",64)//16))
        elif mode=="width":
            current_width=arch.get("d_model",64); width_limit=max(current_width,int(mutation.get("max_d_model",self.max_d_model)))
            arch["d_model"]=min(current_width+int(mutation.get("delta",16)),width_limit); arch["d_ff"]=arch["d_model"]*4
        arch["vocab_size"]=len(tokenizer.vocab)
        if arch==genome.architecture:
            print("[grow] limite arquitetural atingido; mantendo o modelo atual",flush=True)
            return model,genome,tokenizer
        grown=OrganismModel(**arch); old=model.state_dict(); new=grown.state_dict()
        for key in new:
            if key in old and new[key].shape==old[key].shape: new[key].copy_(old[key])
        grown.load_state_dict(new)
        trainer=Trainer(grown); self._restore_training(trainer,training,model,grown)
        genome.generation+=1; genome.architecture=arch; genome.mutations.append(mode); genome.metrics.setdefault("history",[]).append({"stage":"grown","parameters":grown.parameter_count(),"generation":genome.generation}); self.store.save_generation(grown,genome,tokenizer,trainer.optimizer,trainer.scheduler,{"stage":"grown","parameters":grown.parameter_count()},training_step=trainer.step); self._set_current(genome.organism_id)
        report_path=self.root/f"report-{genome.organism_id}.json"
        if report_path.exists():
            report=json.loads(report_path.read_text(encoding="utf-8")); report.update({"generation":genome.generation,"round":genome.generation,"parameters":grown.parameter_count(),"parameter_count":grown.parameter_count(),"layers":grown.config.n_layers,"d_model":grown.config.d_model,"stage":"grown"}); save_report(report_path,report)
        return grown,genome,tokenizer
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
            if max_cycles is None and len(results)>300: del results[:-300]
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1}); current=genome.organism_id
                results.append({"id":current,"generation":genome.generation,"parameters":model.parameter_count(),"stage":"grown"})
                if max_cycles is None and len(results)>300: del results[:-300]
            i+=1
        return results
    def develop(self,data_paths,steps=100,mature_steps=50,grow_every=3,max_cycles=None,max_new_vocab=256,max_new_ngrams=64,stop_file=None):
        current=self.current_id()
        if current is None:
            model,genome,tokenizer=self.genesis(data_paths); current=genome.organism_id
        results=[]; i=0
        while (max_cycles is None or i<max_cycles) and not (stop_file and Path(stop_file).exists()):
            model,genome,metrics=self.cycle(current,data_paths,steps=steps,max_new_vocab=max_new_vocab,max_new_ngrams=max_new_ngrams); current=genome.organism_id
            print(f"[train] gen={genome.generation} eval_loss={metrics['eval_loss']:.4f} params={metrics['parameters']}",flush=True)
            results.append({"stage":"train","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if max_cycles is None and len(results)>300: del results[:-300]
            model,genome,metrics=self.mature(current,steps=mature_steps); current=genome.organism_id
            print(f"[mature] loss={metrics['maturation_loss']:.4f} gen={genome.generation}",flush=True)
            results.append({"stage":"mature","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"maturation_loss":metrics["maturation_loss"]})
            if max_cycles is None and len(results)>300: del results[:-300]
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current({"mode":"layers","delta":1}); current=genome.organism_id
                print(f"[grow] layers={model.config.n_layers} params={model.parameter_count()} gen={genome.generation}",flush=True)
                results.append({"stage":"grow","id":current,"generation":genome.generation,"parameters":model.parameter_count()})
                if max_cycles is None and len(results)>300: del results[:-300]
            i+=1
        return results
