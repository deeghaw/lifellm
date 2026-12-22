from __future__ import annotations
import gc
import json
import os
import time
import torch
from pathlib import Path
from ..core.organism import OrganismFactory
from ..knowledge.corpus import Corpus, is_legacy_dialogue_source
from ..knowledge.curriculum import RETIRED_DOMAINS, ordered_curriculum
from ..cognition.grounding import GroundedKnowledge
from ..knowledge.tokenizer import Tokenizer
from ..learning.replay import ReplayBuffer, ShardedReplay, entry_content_digest
from ..learning.trainer import Trainer, SequenceDataset, sequences
from ..cognition.evaluation import benchmark, save_report
from ..storage.checkpoints import CheckpointStore, Genome
from ..neural.model import OrganismModel

class Lifecycle:
    def __init__(self,root="runs",architecture=None,max_layers=64,max_d_model=512,max_d_ff=8192,replay_sample_size=2000,growth_distill_batches=100,growth_tolerance=0.05,epoch_max_batches=None,eval_docs_per_domain=512,curriculum_order=None,cache_root=None):
        self.root=Path(root); self.cache_root=Path(cache_root) if cache_root is not None else self.root; self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.device="cuda" if torch.cuda.is_available() else "cpu"; self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.max_layers=max_layers; self.max_d_model=max_d_model; self.max_d_ff=max_d_ff; self.curriculum_stages=ordered_curriculum(curriculum_order); self.replay=ShardedReplay.load(self.cache_root/"replay"); removed=self.replay.prune_legacy_dialogue(); self.replay_sample_size=None if replay_sample_size is None or int(replay_sample_size)<=0 else max(1,int(replay_sample_size)); self.growth_distill_batches=None if growth_distill_batches is None or int(growth_distill_batches)<=0 else max(1,int(growth_distill_batches)); self.growth_tolerance=max(0.0,float(growth_tolerance)); self.epoch_max_batches=None if epoch_max_batches is None else max(1,int(epoch_max_batches)); self.eval_docs_per_domain=max(1,int(eval_docs_per_domain)); self.state_path=self.root/"current.json"; self.feeders=[]; self.last_growth_result={}
        if removed: print(f"[replay] removidos {removed} exemplos de dialogo legado com respostas incorretas",flush=True)
    def attach_epub(self,books_dir="data/578 Livros",corpus_dir=None,per_cycle=20,growth=0,max_chars=48000):
        from ..knowledge.epubforager import EpubFeeder
        corpus_dir=corpus_dir or Path("data/livros"); feeder=EpubFeeder(books_dir,corpus_dir,self.root/"epub_work",max_chars=max_chars); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def attach_dump(self,dump_path,corpus_dir=None,per_cycle=20,growth=0,max_chars=20000):
        from ..knowledge.wikidump import DumpFeeder
        corpus_dir=corpus_dir or Path("data/wikipedia"); feeder=DumpFeeder(dump_path,corpus_dir,Path("data/wiki_work"),max_chars=max_chars); self.feeders.append((feeder,per_cycle,growth)); return feeder
    def _corpus_files(self,paths):
        """Expand paths to ingestible files, mirroring Corpus.load filters."""
        files=[]
        for item in paths:
            p=Path(item)
            candidates=[p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
            for f in candidates:
                if f.is_file() and f.suffix.lower() in {".txt",".md",".jsonl",".csv"} and not is_legacy_dialogue_source(f):
                    parent=f.parent.name
                    domain=f.parent.parent.name if parent in {"gerado","fontes"} else (parent or "geral")
                    if domain.casefold() in RETIRED_DOMAINS:
                        continue
                    files.append(f)
        return files

    def _load_new_documents(self,paths,tokenizer):
        """Load only files whose content changed since the last ingest."""
        candidates=self._corpus_files(paths)
        fresh=[f for f in candidates if self.replay.file_changed(f)]
        corpus=Corpus.load(fresh,tokenizer) if fresh else Corpus(Path("data/knowledge"))
        return corpus,fresh

    def genesis(self,corpus_paths):
        print("[genesis] carregando corpus inicial...",flush=True)
        tokenizer=Tokenizer(); corpus,loaded=self._load_new_documents(corpus_paths,tokenizer); docs=[d.text for d in corpus.documents]; print(f"[genesis] {len(corpus)} documentos; construindo vocabulário...",flush=True); tokenizer.grow(docs,100000); tokenizer.grow_characters(docs); tokenizer.grow_ngrams(docs,1000)
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,extra={"stage":"genesis"}); self.replay.add(corpus,"genesis",tokenizer); self.replay.mark_files(loaded); save_report(self.root/f"report-{genome.organism_id}.json",{"stage":"genesis","generation":0,"round":0,"parameters":model.parameter_count(),"vocab_size":len(tokenizer.vocab),"input_documents":len(corpus),"corpus_documents":len(self.replay)}); self._set_current(genome.organism_id); print(f"[genesis] id={genome.organism_id} params={model.parameter_count()} vocab={len(tokenizer.vocab)}",flush=True); self._release_memory(); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _set_current(self,organism_id:str):
        self.state_path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"current":organism_id}),encoding="utf-8")
        os.replace(temporary,self.state_path)
    def _release_memory(self):
        """Drop derived caches between phases; checkpoints and replay stay on disk."""
        self.replay.release_cache()
        gc.collect()
        if self.device=="cuda": torch.cuda.empty_cache()
    def current_id(self)->str|None:
        if not self.state_path.exists(): return None
        return json.loads(self.state_path.read_text(encoding="utf-8")).get("current")
    @staticmethod
    def _corpus(documents,root):
        corpus=Corpus(Path(root)); corpus.documents=list(documents)
        return corpus

    def _validation_entries(self,val_entries):
        """Deterministic per-domain subset of the validation archive (excluding retired domains)."""
        by_domain={}
        for entry in sorted(val_entries,key=lambda e:str(e.get("content_digest",""))):
            domain=str(entry.get("domain","geral"))
            if domain.casefold() in RETIRED_DOMAINS:
                continue
            by_domain.setdefault(domain,[]).append(entry)
        return [entry for domain in sorted(by_domain) for entry in by_domain[domain][:self.eval_docs_per_domain]]

    def _validation_documents(self,val_entries,tokenizer):
        return self.replay.materialize(self._validation_entries(val_entries),tokenizer)

    def _sample_rehearsal(self,new_documents=(),limit=None,tokenizer=None,include_validation=True):
        train_entries,val_entries=self.replay.partition()
        val_digests={entry_content_digest(entry) for entry in val_entries}
        retired_digests={
            entry_content_digest(entry)
            for entry in train_entries
            if str(entry.get("domain","geral")).casefold() in RETIRED_DOMAINS
        }
        excluded_digests=val_digests | retired_digests
        new_digests={
            document.content_digest
            for document in new_documents
            if document.content_digest not in excluded_digests
            and document.domain.casefold() not in RETIRED_DOMAINS
        }
        limit=self.replay_sample_size if limit is None else max(1,int(limit))
        if limit is None:
            limit=max(1,len(train_entries)-len(retired_digests))
        quotas={
            "dialogo":min(max(1,limit//5),400) if limit>=5 else limit,
            "livros":min(max(1,limit//4),500) if limit>=4 else limit,
            "linguagem":min(limit//10,200),
            "semantica":min(limit//10,200),
            "raciocinio":min(limit//10,200),
            "wikipedia":min(limit//6,300),
            "matematica":min(limit//30,60),
            "ciencias":min(limit//30,60),
        }
        selected_entries=self.replay.sample_entries(
            limit=limit,
            quotas=quotas,
            exclude_digests=excluded_digests,
            include_digests=new_digests,
        )
        selected=self.replay.materialize(selected_entries,tokenizer)
        validation_entries=self._validation_entries(val_entries)
        validation_documents=self.replay.materialize(validation_entries,tokenizer) if include_validation else []
        selected_ids={document.content_digest for document in selected}
        domain_counts={}
        for document in selected:
            domain_counts[document.domain]=domain_counts.get(document.domain,0)+1
        active_train=len(train_entries)-len(retired_digests)
        stats={
            "archive_documents":len(self.replay),
            "training_documents_available":max(0,active_train),
            "validation_documents":len(validation_entries),
            "validation_archive_documents":len(val_entries),
            "replay_documents_selected":len(selected),
            "new_documents_selected":len(selected_ids & new_digests),
            "replay_domain_counts":domain_counts,
            "replay_coverage":len(selected)/max(active_train,1),
        }
        return selected,validation_documents,stats

    def _evaluate_domains(self,model,tokenizer,documents,max_batches=40,capture_routing=False):
        model.eval()
        trainer=Trainer(model,device=self.device)
        grouped={}
        for document in documents:
            grouped.setdefault(document.domain,[]).append(document)
        losses={}; routing={}
        for domain,domain_documents in sorted(grouped.items()):
            if capture_routing:
                model.reset_moe_routing_stats()
            items=sequences(self._corpus(domain_documents,self.cache_root/"evaluation"),tokenizer,model.config.max_seq_len)
            if not items:
                continue
            losses[domain]=trainer.evaluate(
                SequenceDataset(items,model.config.max_seq_len),
                batch_size=trainer.batch_size,
                max_batches=max_batches,
            )
            if capture_routing:
                routing[domain]=model.moe_routing_metrics()
        return (losses,routing) if capture_routing else losses

    def _train_with_budget(self,trainer,data,budget_steps,max_epochs,batch_size=None):
        """Train up to budget_steps optimizer updates, preserving old epoch caps for small data."""
        start_step=trainer.step
        history=[]
        for _ in range(max(1,int(max_epochs))):
            remaining=int(budget_steps)-(trainer.step-start_step)
            if remaining<=0:
                break
            cap=remaining if self.epoch_max_batches is None else min(self.epoch_max_batches,remaining)
            history.append(trainer.train_epoch(data,batch_size=batch_size or trainer.batch_size,max_batches=cap))
        loss=sum(history)/len(history) if history else 0.0
        return loss,trainer.step-start_step

    def _growth_quality(self,before,after):
        if not before:
            return False,"sem_validacao_por_dominio"
        regressions={}
        for domain,baseline in before.items():
            candidate=after.get(domain)
            if not torch.isfinite(torch.tensor(baseline)):
                regressions[domain]="baseline_invalida"
                continue
            if candidate is None or not torch.isfinite(torch.tensor(candidate)):
                regressions[domain]="sem_metrica"
                continue
            allowed=self.growth_tolerance*max(abs(baseline),1.0)
            if candidate>baseline+allowed:
                regressions[domain]={"before":baseline,"after":candidate,"allowed_delta":allowed}
        if regressions:
            return False,regressions
        return True,"sem_regressao_acima_do_limite"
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
        cycle_started=time.perf_counter()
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
        new_corpus,loaded_files=self._load_new_documents(paths,parent_tokenizer)
        known={entry_content_digest(entry) for entry in self.replay.entries}
        new_docs=[d for d in new_corpus.documents if d.content_digest not in known]
        doc_texts=[d.text for d in new_docs]; added=parent_tokenizer.grow(doc_texts,max_new_vocab); added+=parent_tokenizer.grow_characters(doc_texts); added+=parent_tokenizer.grow_ngrams(doc_texts,max_new_ngrams)
        self.replay.add(new_corpus,"cycle",parent_tokenizer)
        if loaded_files: self.replay.mark_files(loaded_files)
        train_docs,eval_docs,replay_metrics=self._sample_rehearsal(new_docs,tokenizer=parent_tokenizer)
        train_corpus=self._corpus(train_docs,self.cache_root/"knowledge")
        eval_corpus=self._corpus(eval_docs,self.cache_root/"evaluation")
        print(f"[cycle] replay={len(train_docs)} docs ({len(eval_docs)} validacao, {len(new_docs)} novos) | +{added} tokens | vocab={len(parent_tokenizer.vocab)}",flush=True)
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
        datasets=list(dict.fromkeys(parent_genome.datasets+[str(x) for x in paths]))
        genome=Genome(self._new_id(),parent_genome.organism_id,parent_genome.generation+1 if create_child else parent_genome.generation,architecture,parent_tokenizer.revision,datasets,parent_genome.mutations.copy())
        trainer=Trainer(model); self._restore_training(trainer,parent_training,parent_model,model)
        domain_metrics={}
        encoded_cache={}
        trained_domains=set()
        for stage in self.curriculum_stages:
            stage_items=sequences(train_corpus,parent_tokenizer,model.config.max_seq_len,stage.domains,encoded_cache)
            if not stage_items: continue
            data=SequenceDataset(stage_items,model.config.max_seq_len)
            weight=getattr(stage,"weight",1.0)
            max_epochs=max(1,int(steps//20*weight))
            budget_steps=max(1,int(round(steps*weight)))
            stage_loss,stage_updates=self._train_with_budget(trainer,data,budget_steps,max_epochs)
            trained_domains.update(stage.domains)
            domain_metrics[stage.name]={"train_loss":stage_loss,"sequences":len(stage_items),"updates":stage_updates}
            if stage.name=="dialogue":
                holdout_items=sequences(eval_corpus,parent_tokenizer,model.config.max_seq_len,stage.domains,encoded_cache)
                if holdout_items:
                    holdout_data=SequenceDataset(holdout_items,model.config.max_seq_len)
                    domain_metrics[stage.name]["eval_loss"]=trainer.evaluate(holdout_data,batch_size=trainer.batch_size,max_batches=10)
                    domain_metrics[stage.name]["token_eval_loss"]=domain_metrics[stage.name]["eval_loss"]
            stage_log=f"[train:{stage.name}] loss={domain_metrics[stage.name]['train_loss']:.4f}"
            if stage.name=="dialogue": stage_log=f"[train:dialogue] token_loss={domain_metrics[stage.name]['train_loss']:.4f}"
            if "eval_loss" in domain_metrics[stage.name]: stage_log+=f" token_eval_loss={domain_metrics[stage.name]['eval_loss']:.4f}" if stage.name=="dialogue" else f" eval_loss={domain_metrics[stage.name]['eval_loss']:.4f}"
            print(f"{stage_log} seqs={len(stage_items)} updates={stage_updates}",flush=True)
        uncovered_domains=sorted({document.domain for document in train_docs if document.domain.casefold() not in RETIRED_DOMAINS}-trained_domains)
        for domain in uncovered_domains:
            domain_docs=[document for document in train_docs if document.domain==domain]
            domain_corpus=self._corpus(domain_docs,self.cache_root/"knowledge-unmapped"/domain)
            domain_items=sequences(domain_corpus,parent_tokenizer,model.config.max_seq_len,cache=encoded_cache)
            if not domain_items: continue
            data=SequenceDataset(domain_items,model.config.max_seq_len)
            archive_loss,archive_updates=self._train_with_budget(trainer,data,max(1,int(round(steps*0.5))),max(1,steps//20))
            domain_metrics[f"archive:{domain}"]={"train_loss":archive_loss,"sequences":len(domain_items),"documents":len(domain_docs),"updates":archive_updates}
        grounded=GroundedKnowledge(Path(__file__).resolve().parents[2]); pair_train,pair_eval=grounded.split_semantic_pairs()
        if len(pair_train)>=2 and len(pair_eval)>=2:
            association_loss=trainer.train_semantic_pairs(pair_train,parent_tokenizer,epochs=6,batch_size=min(16,max(2,trainer.batch_size)),max_batches=12)
            association_eval=trainer.evaluate_semantic_pairs(pair_eval,parent_tokenizer)
            dialogue_metrics=domain_metrics.setdefault("dialogue",{"train_loss":float("inf"),"sequences":0})
            dialogue_metrics.update({"association_loss":association_loss,"association_eval_loss":association_eval["loss"],"association_top1":association_eval["top1"],"association_train_pairs":len(pair_train),"association_validation_pairs":association_eval["pairs"]})
            print(f"[meaning:dialogue] train_loss={association_loss:.4f} validation_loss={association_eval['loss']:.4f} top1={association_eval['top1']:.4f} train_pairs={len(pair_train)} validation_pairs={association_eval['pairs']}",flush=True)
        replay_items=sequences(eval_corpus,parent_tokenizer,model.config.max_seq_len); eval_data=SequenceDataset(replay_items,model.config.max_seq_len); eval_loss=trainer.evaluate(eval_data,batch_size=trainer.batch_size,max_batches=40) if replay_items else float("inf")
        domain_eval=self._evaluate_domains(model,parent_tokenizer,eval_docs)
        print(f"[eval] loss={eval_loss:.4f} params={model.parameter_count()}",flush=True)
        stage_losses=[value["train_loss"] for value in domain_metrics.values() if torch.isfinite(torch.tensor(value.get("train_loss",float("inf"))))]
        cycle_seconds=round(time.perf_counter()-cycle_started,3)
        metrics={"stage":"cycle","train_loss":sum(stage_losses)/max(len(stage_losses),1),"eval_loss":eval_loss,"eval_by_domain":domain_eval,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"input_documents":len(new_corpus),"corpus_documents":len(self.replay),"new_documents":len(new_docs),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"round":genome.generation,"duration_seconds":cycle_seconds,**replay_metrics}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,{"stage":"cycle","metrics":metrics},training_step=trainer.step); save_report(self.root/f"report-{genome.organism_id}.json",metrics); self._set_current(genome.organism_id); self._release_memory(); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,training=self.store.load_generation(parent_id,self.device)
        replay_docs,_,replay_metrics=self._sample_rehearsal(tokenizer=tokenizer,include_validation=False)
        corpus=self._corpus(replay_docs,self.cache_root/"replay-train")
        data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len)
        trainer=Trainer(model); self._restore_training(trainer,training,model,model)
        maturation_loss,maturation_updates=self._train_with_budget(trainer,data,max(1,int(steps)),max(1,steps//20))
        child=Genome(self._new_id(),genome.organism_id,genome.generation,dict(genome.architecture),tokenizer.revision,genome.datasets.copy(),genome.mutations.copy())
        metrics={"stage":"mature","maturation_loss":maturation_loss,"maturation_updates":maturation_updates,"parameters":model.parameter_count(),"generation":child.generation,"round":child.generation,**replay_metrics}
        grounded=GroundedKnowledge(Path(__file__).resolve().parents[2]); pair_train,pair_eval=grounded.split_semantic_pairs()
        if len(pair_train)>=2 and len(pair_eval)>=2:
            association_loss=trainer.train_semantic_pairs(pair_train,tokenizer,epochs=2,batch_size=min(16,max(2,trainer.batch_size)),max_batches=12); association_eval=trainer.evaluate_semantic_pairs(pair_eval,tokenizer)
            metrics.update({"association_loss":association_loss,"association_eval_loss":association_eval["loss"],"association_top1":association_eval["top1"],"association_validation_pairs":association_eval["pairs"]})
            print(f"[meaning:dialogue] stage=mature train_loss={association_loss:.4f} validation_loss={association_eval['loss']:.4f} top1={association_eval['top1']:.4f} train_pairs={len(pair_train)} validation_pairs={association_eval['pairs']}",flush=True)
        child.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,child,tokenizer,trainer.optimizer,trainer.scheduler,{"stage":"mature","metrics":metrics},training_step=trainer.step)
        save_report(self.root/f"report-{child.organism_id}.json",metrics)
        self._set_current(child.organism_id)
        self._release_memory()
        return model,child,metrics
    def grow(self,parent_id,mutation):
        return self._grow_from(parent_id,mutation)
    def grow_current(self,mutation=None):
        current=self.current_id()
        if current is None: raise RuntimeError("Nenhum organismo atual. Execute genesis primeiro.")
        return self._grow_from(current,mutation)

    @staticmethod
    def _graft_same_shape(grown,parent):
        old_state=parent.state_dict()
        with torch.no_grad():
            for name,param in grown.named_parameters():
                old=old_state.get(name)
                if old is not None and old.shape==param.shape:
                    param.copy_(old)

    @staticmethod
    def _graft_ffn_sequence(new_seq,old_seq):
        """Widen an MLP by appending hidden units whose output weights start at zero."""
        with torch.no_grad():
            old_ff=old_seq[0].weight.shape[0]
            new_seq[0].weight[:old_ff].copy_(old_seq[0].weight)
            new_seq[0].bias[:old_ff].copy_(old_seq[0].bias)
            new_seq[2].weight[:,:old_ff].copy_(old_seq[2].weight)
            new_seq[2].weight[:,old_ff:].zero_()
            new_seq[2].bias.copy_(old_seq[2].bias)

    def _graft_ffn(self,grown,parent):
        for new_block,old_block in zip(grown.blocks,parent.blocks):
            if hasattr(new_block.mlp,"experts"):
                pairs=list(zip(new_block.mlp.experts,old_block.mlp.experts))
            else:
                pairs=[(new_block.mlp,old_block.mlp)]
            for new_seq,old_seq in pairs:
                self._graft_ffn_sequence(new_seq,old_seq)

    def _graft_experts(self,grown,parent,added,router_margin,noise_scale):
        old_experts=parent.config.num_experts
        for layer_index in grown.config.moe_layers:
            new_mlp=grown.blocks[layer_index].mlp; old_mlp=parent.blocks[layer_index].mlp
            with torch.no_grad():
                w=new_mlp.router.weight; ow=old_mlp.router.weight
                w[:old_experts].copy_(ow)
                for j in range(added):
                    e=old_experts+j; src=j%old_experts
                    w[e].copy_(ow[src]-router_margin)
                    new_mlp.experts[e].load_state_dict(old_mlp.experts[src].state_dict())
                    if noise_scale>0:
                        for param in new_mlp.experts[e].parameters():
                            param.add_(torch.randn_like(param)*param.std().clamp_min(1e-8)*noise_scale)

    def _graft_dmodel(self,grown,parent,repeat):
        """Net2Net-style channel duplication preserving the residual function.

        Stream convention: each old channel j is replicated k times. Consumers
        split incoming weights by k across copies; producers tile outgoing rows;
        qkv/proj are handled per attention head so scores stay identical.
        """
        k=repeat; d_old=parent.config.d_model; d_new=grown.config.d_model
        old_state=parent.state_dict()
        with torch.no_grad():
            for name,param in grown.named_parameters():
                old=old_state.get(name)
                if old is None:
                    continue
                if name in ("embed.weight","pos.weight"):
                    param.view(param.shape[0],k,d_old).copy_(old.unsqueeze(1))
                elif name.endswith("attn.qkv.weight"):
                    param.view(3,k,d_old,k,d_old).copy_(old.view(3,1,d_old,1,d_old)/k)
                elif name.endswith("attn.proj.weight"):
                    param.view(k,d_old,k,d_old).copy_(old.view(1,d_old,1,d_old)/k)
                elif param.ndim==2 and old.shape[1]==d_old and param.shape[1]==d_new:
                    param.view(param.shape[0],k,d_old).copy_(old.unsqueeze(1)/k)
                elif param.ndim==2 and old.shape[0]==d_old and param.shape[0]==d_new:
                    param.view(k,d_old,param.shape[1]).copy_(old.unsqueeze(0))
                elif param.ndim==1 and old.shape[0]==d_old and param.shape[0]==d_new and not name.endswith(".0.bias"):
                    param.view(k,d_old).copy_(old)
                elif old.shape==param.shape:
                    param.copy_(old)

    def _growth_prefixes(self,mode,grown,parent,previous_layers,arch):
        if mode in {"layers","moe"}:
            return tuple(f"blocks.{index}." for index in range(previous_layers,arch["n_layers"]))
        if mode=="experts":
            prefixes=[]; e_old=parent.config.num_experts; e_new=grown.config.num_experts
            for index in arch.get("moe_layers",[]):
                prefixes.append(f"blocks.{index}.mlp.router.weight")
                for e in range(e_old,e_new):
                    prefixes.append(f"blocks.{index}.mlp.experts.{e}.")
            return tuple(prefixes)
        if mode=="ffn":
            return tuple(f"blocks.{index}.mlp." for index in range(arch["n_layers"]))
        return None

    def _growth_probe_error(self,parent,grown,tokenizer,documents):
        if not documents:
            return float("inf")
        ids=tokenizer.encode(documents[0].text)[:parent.config.max_seq_len]
        if len(ids)<2:
            return float("inf")
        x=torch.tensor([ids[:-1]],dtype=torch.long,device=self.device)
        parent.eval(); grown.eval()
        with torch.no_grad():
            parent_logits,_=parent(x)
            grown_logits,_=grown(x)
        return float((parent_logits.float()-grown_logits.float()).abs().max().item())

    def _grow_from(self,parent_id,mutation=None):
        model,genome,tokenizer,training=self.store.load_generation(parent_id,self.device)
        mutation=mutation or {"mode":"moe","delta":1}
        mode=mutation.get("mode","moe")
        if mode not in {"layers","moe","experts","ffn","dmodel"}:
            raise ValueError("Modos de crescimento: 'layers', 'moe', 'experts', 'ffn', 'dmodel'.")
        arch=dict(genome.architecture); arch["vocab_size"]=len(tokenizer.vocab)
        previous_layers=arch.get("n_layers",1)
        details={}; rejected=None
        if mode in {"layers","moe"}:
            delta=int(mutation.get("delta",1))
            if delta<1:
                raise ValueError("O crescimento precisa adicionar pelo menos uma camada.")
            layer_limit=max(previous_layers,int(mutation.get("max_layers",self.max_layers)))
            arch["n_layers"]=min(previous_layers+delta,layer_limit)
            if mode=="moe":
                moe_layers=list(arch.get("moe_layers",[]))
                if previous_layers not in moe_layers:
                    moe_layers.append(previous_layers)
                experts=int(mutation.get("num_experts",arch.get("num_experts",4)))
                if arch.get("moe_layers") and experts!=int(arch.get("num_experts",experts)):
                    raise ValueError("O número de experts precisa permanecer igual nas camadas MoE existentes.")
                arch["moe_layers"]=moe_layers
                arch["num_experts"]=experts
                arch["moe_top_k"]=int(mutation.get("moe_top_k",arch.get("moe_top_k",min(2,experts))))
                arch["moe_aux_loss_weight"]=float(mutation.get("moe_aux_loss_weight",arch.get("moe_aux_loss_weight",0.01)))
            if arch["n_layers"]==previous_layers:
                rejected={"accepted":False,"reason":"limite_de_camadas","parent_id":parent_id}
        elif mode=="experts":
            if not arch.get("moe_layers"):
                raise ValueError("mode='experts' exige camadas MoE existentes; use mode='moe' antes.")
            delta=int(mutation.get("delta",1))
            if delta<1:
                raise ValueError("O crescimento precisa adicionar pelo menos um expert.")
            old_e=int(arch.get("num_experts",4)); new_e=min(old_e+delta,int(mutation.get("max_experts",16)))
            if new_e==old_e:
                rejected={"accepted":False,"reason":"limite_de_experts","parent_id":parent_id}
            arch["num_experts"]=new_e
            arch["moe_top_k"]=min(int(arch.get("moe_top_k",2)),new_e)
            details={"experts_before":old_e,"experts_after":new_e}
        elif mode=="ffn":
            old_ff=int(arch.get("d_ff",256)); delta=int(mutation.get("delta",max(1,old_ff//2)))
            if delta<1:
                raise ValueError("O crescimento precisa adicionar pelo menos uma unidade oculta.")
            new_ff=min(old_ff+delta,self.max_d_ff)
            if new_ff==old_ff:
                rejected={"accepted":False,"reason":"limite_de_d_ff","parent_id":parent_id}
            arch["d_ff"]=new_ff
            details={"d_ff_before":old_ff,"d_ff_after":new_ff}
        elif mode=="dmodel":
            repeat=int(mutation.get("repeat",2)); d_old=int(arch.get("d_model",64)); n_old=int(arch.get("n_heads",4))
            repeat=min(repeat,max(1,self.max_d_model//d_old))
            if repeat<2:
                rejected={"accepted":False,"reason":"limite_de_d_model","parent_id":parent_id}
            arch["d_model"]=d_old*repeat; arch["n_heads"]=n_old*repeat; arch["head_tied"]=False
            details={"d_model_before":d_old,"d_model_after":arch["d_model"],"n_heads_before":n_old,"n_heads_after":arch["n_heads"],"repeat":repeat}
        if rejected is not None:
            self.last_growth_result=rejected
            return model,genome,tokenizer

        grown=OrganismModel(**arch).to(self.device)
        if mode in {"layers","moe"}:
            old_state=model.state_dict(); new_state=grown.state_dict()
            for key in new_state:
                if key in old_state and new_state[key].shape==old_state[key].shape:
                    new_state[key].copy_(old_state[key])
            grown.load_state_dict(new_state)
            for layer_index in range(previous_layers,arch["n_layers"]):
                OrganismModel.initialize_identity_block(grown.blocks[layer_index])
        elif mode=="experts":
            self._graft_same_shape(grown,model)
            self._graft_experts(grown,model,arch["num_experts"]-model.config.num_experts,float(mutation.get("router_margin",1.0)),float(mutation.get("noise",0.1)))
        elif mode=="ffn":
            self._graft_same_shape(grown,model)
            self._graft_ffn(grown,model)
        elif mode=="dmodel":
            self._graft_dmodel(grown,model,int(details["repeat"]))
            noise=float(mutation.get("noise",0.02))
            if noise>0:
                with torch.no_grad():
                    for param in grown.parameters():
                        param.add_(torch.randn_like(param)*param.std().clamp_min(1e-8)*noise)

        train_docs,validation_docs,replay_metrics=self._sample_rehearsal(tokenizer=tokenizer)
        preservation_error=self._growth_probe_error(model,grown,tokenizer,train_docs or validation_docs)
        before=self._evaluate_domains(model,tokenizer,validation_docs)
        training_corpus=self._corpus(train_docs,self.cache_root/"growth-replay")
        train_items=sequences(training_corpus,tokenizer,grown.config.max_seq_len)
        trainer=Trainer(grown,device=self.device)
        self._restore_training(trainer,training,model,grown)

        boosted_mlps=[]
        if mode=="experts" and train_items:
            boost=(arch["num_experts"]-model.config.num_experts,float(mutation.get("boost",3.0)))
            for index in arch.get("moe_layers",[]):
                grown.blocks[index].mlp.logit_boost=boost; boosted_mlps.append(grown.blocks[index].mlp)
        try:
            if train_items:
                prefixes=self._growth_prefixes(mode,grown,model,previous_layers,arch)
                distill_batches=mutation.get("distill_batches",self.growth_distill_batches)
                if distill_batches is not None:
                    distill_batches=int(distill_batches)
                distillation=trainer.train_distillation(
                    model,
                    SequenceDataset(train_items,grown.config.max_seq_len),
                    prefixes,
                    teacher_vocab_size=model.config.vocab_size,
                    max_batches=distill_batches,
                )
            else:
                distillation={"loss":0.0,"token_loss":0.0,"distill_loss":0.0,"batches":0}
        finally:
            for mlp in boosted_mlps:
                mlp.logit_boost=None

        after,expert_routing=self._evaluate_domains(grown,tokenizer,validation_docs,capture_routing=True)
        accepted,quality=self._growth_quality(before,after)
        if not validation_docs:
            accepted=False
            quality="sem_documentos_de_validacao"
        if mode in {"layers","moe","ffn"} and preservation_error>1e-5:
            accepted=False
            quality={"identity_error":preservation_error,"quality_gate":quality}
        if not train_items:
            accepted=False
            quality="sem_exemplos_de_replay_para_treinar_a_nova_camada"

        child=Genome(self._new_id(),genome.organism_id,genome.generation+1,arch,tokenizer.revision,genome.datasets.copy(),genome.mutations+[mode])
        result={
            "stage":"growth",
            "accepted":accepted,
            "reason":quality,
            "parent_id":genome.organism_id,
            "candidate_id":child.organism_id,
            "parameters_before":model.parameter_count(),
            "parameters_after":grown.parameter_count(),
            "layers_before":previous_layers,
            "layers_after":arch["n_layers"],
            "growth_mode":mode,
            "identity_max_abs_error":preservation_error,
            "validation_before":before,
            "validation_after":after,
            "expert_routing":expert_routing,
            "distillation":distillation,
            **details,
            **replay_metrics,
        }
        child.metrics.setdefault("history",[]).append(result)
        self.store.save_generation(
            grown,child,tokenizer,trainer.optimizer,trainer.scheduler,
            {"stage":"growth_candidate","growth":result},training_step=trainer.step,
        )
        save_report(self.root/f"report-{child.organism_id}.json",result)
        self.last_growth_result=result
        if accepted:
            self._set_current(child.organism_id)
            print(f"[grow] aceito: mode={mode} {details}; replay={len(train_docs)}; erro_identidade={preservation_error:.2e}",flush=True)
            self._release_memory()
            return grown,child,tokenizer
        print(f"[grow] rejeitado; checkpoint atual preservado ({quality})",flush=True)
        self._release_memory()
        return model,genome,tokenizer
    @staticmethod
    def _growth_mutation(mode="moe",delta=1,repeat=2,boost=3.0):
        return {"mode":mode,"delta":delta,"repeat":repeat,"boost":boost}

    def evolve_cycles(self,data_paths,cycles=3,steps=100,grow_every=1,grow_mode="moe",grow_delta=1,grow_repeat=2,grow_boost=3.0):
        model,genome,tokenizer=self.genesis(data_paths); results=[{"id":genome.organism_id,"generation":0,"parameters":model.parameter_count()}]
        for i in range(cycles):
            model,genome,metrics=self.cycle(genome.organism_id,data_paths,steps=steps)
            results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if grow_every and (i+1)%grow_every==0 and i+1<cycles:
                model,genome,tokenizer=self.grow_current(self._growth_mutation(grow_mode,grow_delta,grow_repeat,grow_boost))
                results.append({"stage":"growth",**self.last_growth_result,"id":genome.organism_id,"generation":genome.generation,"parameters":model.parameter_count()})
        return results
    @staticmethod
    def _stop_requested(stop_file):
        return bool(stop_file and Path(stop_file).exists())

    def continuous(self,data_paths,steps=100,grow_every=1,max_cycles=None,grow_mode="moe",grow_delta=1,grow_repeat=2,grow_boost=3.0,stop_file=None):
        current=self.current_id()
        if current is None:
            model,genome,tokenizer=self.genesis(data_paths); current=genome.organism_id
        results=[]; i=0
        while (max_cycles is None or i<max_cycles) and not self._stop_requested(stop_file):
            model,genome,metrics=self.cycle(current,data_paths,steps=steps); current=genome.organism_id
            results.append({"id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if max_cycles is None and len(results)>300: del results[:-300]
            if self._stop_requested(stop_file):
                print("[stop] ciclo salvo; encerrando antes do crescimento",flush=True)
                break
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current(self._growth_mutation(grow_mode,grow_delta,grow_repeat,grow_boost)); current=genome.organism_id
                results.append({"stage":"growth",**self.last_growth_result,"id":current,"generation":genome.generation,"parameters":model.parameter_count()})
                if max_cycles is None and len(results)>300: del results[:-300]
            i+=1
        return results

    def develop(self,data_paths,steps=100,mature_steps=50,grow_every=3,max_cycles=None,max_new_vocab=256,max_new_ngrams=64,stop_file=None,grow_mode="moe",grow_delta=1,grow_repeat=2,grow_boost=3.0):
        current=self.current_id()
        if current is None:
            model,genome,tokenizer=self.genesis(data_paths); current=genome.organism_id
        results=[]; i=0
        while (max_cycles is None or i<max_cycles) and not self._stop_requested(stop_file):
            model,genome,metrics=self.cycle(current,data_paths,steps=steps,max_new_vocab=max_new_vocab,max_new_ngrams=max_new_ngrams); current=genome.organism_id
            print(f"[train] gen={genome.generation} eval_loss={metrics['eval_loss']:.4f} params={metrics['parameters']}",flush=True)
            results.append({"stage":"train","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if max_cycles is None and len(results)>300: del results[:-300]
            if self._stop_requested(stop_file):
                print("[stop] ciclo salvo; encerrando antes da maturacao",flush=True)
                break
            model,genome,metrics=self.mature(current,steps=mature_steps); current=genome.organism_id
            print(f"[mature] loss={metrics['maturation_loss']:.4f} gen={genome.generation}",flush=True)
            results.append({"stage":"mature","id":current,"generation":genome.generation,"parameters":metrics["parameters"],"maturation_loss":metrics["maturation_loss"]})
            if max_cycles is None and len(results)>300: del results[:-300]
            if self._stop_requested(stop_file):
                print("[stop] maturacao salva; encerrando antes do crescimento",flush=True)
                break
            if grow_every and ((i+1)%grow_every==0):
                model,genome,tokenizer=self.grow_current(self._growth_mutation(grow_mode,grow_delta,grow_repeat,grow_boost)); current=genome.organism_id
                growth=self.last_growth_result
                print(f"[grow] accepted={growth.get('accepted',False)} layers={model.config.n_layers} params={model.parameter_count()} gen={genome.generation}",flush=True)
                results.append({"stage":"growth",**growth,"id":current,"generation":genome.generation,"parameters":model.parameter_count()})
                if max_cycles is None and len(results)>300: del results[:-300]
            i+=1
        return results
