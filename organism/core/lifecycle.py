from __future__ import annotations
import hashlib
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
    def __init__(self,root="runs",architecture=None,max_layers=64,max_d_model=512,replay_sample_size=None,growth_distill_batches=None,growth_tolerance=0.05):
        self.root=Path(root); self.store=CheckpointStore(self.root/"checkpoints"); self.factory=OrganismFactory(self.store); self.device="cuda" if torch.cuda.is_available() else "cpu"; self.architecture=architecture or {"d_model":64,"n_heads":4,"n_layers":2,"d_ff":256,"max_seq_len":128,"dropout":0.1}; self.max_layers=max_layers; self.max_d_model=max_d_model; self.curriculum_stages=DEFAULT_CURRICULUM; self.replay=ReplayBuffer.load(self.root/"replay"); removed=self.replay.prune_legacy_dialogue(); self.replay_sample_size=None if replay_sample_size is None else max(1,int(replay_sample_size)); self.growth_distill_batches=None if growth_distill_batches is None else max(1,int(growth_distill_batches)); self.growth_tolerance=max(0.0,float(growth_tolerance)); self.state_path=self.root/"current.json"; self.feeders=[]; self.last_growth_result={}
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
        architecture={**self.architecture,"vocab_size":len(tokenizer.vocab)}; model=OrganismModel(**architecture); genome=Genome(self._new_id(),None,0,architecture,tokenizer.revision,[str(x) for x in corpus_paths]); self.store.save_generation(model,genome,tokenizer,extra={"stage":"genesis"}); self.replay.add(corpus,"genesis"); self._set_current(genome.organism_id); print(f"[genesis] id={genome.organism_id} params={model.parameter_count()} vocab={len(tokenizer.vocab)}",flush=True); return model,genome,tokenizer
    def _new_id(self): import uuid; return uuid.uuid4().hex[:12]
    def _set_current(self,organism_id:str): self.state_path.write_text(json.dumps({"current":organism_id}),encoding="utf-8")
    def current_id(self)->str|None:
        if not self.state_path.exists(): return None
        return json.loads(self.state_path.read_text(encoding="utf-8")).get("current")
    @staticmethod
    def _is_holdout(document):
        return int(document.digest[:2],16)%10==0

    def _replay_split(self):
        """Use a stable document-level validation split over the complete archive."""
        documents=self.replay.documents()
        training=[document for document in documents if not self._is_holdout(document)]
        validation=[document for document in documents if self._is_holdout(document)]
        if len(documents)>=2 and not validation:
            validation=[min(documents,key=lambda document:document.digest)]
            validation_ids={document.content_digest for document in validation}
            training=[document for document in documents if document.content_digest not in validation_ids]
        elif len(documents)>=2 and not training:
            validation=sorted(validation,key=lambda document:document.digest)
            training=validation[1:]
            validation=validation[:1]
        return training,validation

    @staticmethod
    def _corpus(documents,root):
        corpus=Corpus(Path(root)); corpus.documents=list(documents)
        return corpus

    def _sample_rehearsal(self,new_documents=(),limit=None):
        training_documents,validation_documents=self._replay_split()
        validation_digests={document.content_digest for document in validation_documents}
        new_digests={document.content_digest for document in new_documents if document.content_digest not in validation_digests}
        limit=self.replay_sample_size if limit is None else max(1,int(limit))
        if limit is None:
            limit=max(1,len(training_documents))
        selected=self.replay.sample_stratified(
            limit=limit,
            quotas={"dialogo":min(100,limit//8),"programacao":min(100,limit//8),"infra_redes":min(100,limit//8)},
            exclude_digests=validation_digests,
            include_digests=new_digests,
        )
        selected_ids={document.content_digest for document in selected}
        domain_counts={}
        for document in selected:
            domain_counts[document.domain]=domain_counts.get(document.domain,0)+1
        stats={
            "archive_documents":len(self.replay),
            "training_documents_available":len(training_documents),
            "validation_documents":len(validation_documents),
            "replay_documents_selected":len(selected),
            "new_documents_selected":len(selected_ids & new_digests),
            "replay_domain_counts":domain_counts,
            "replay_coverage":len(selected)/max(len(training_documents),1),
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
            items=sequences(self._corpus(domain_documents,self.root/"evaluation"),tokenizer,model.config.max_seq_len)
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
        known={e.get("content_digest") or hashlib.sha256(e.get("text","").encode()).hexdigest() for e in self.replay.entries}
        new_docs=[d for d in new_corpus.documents if d.content_digest not in known]
        self.replay.add(new_corpus,"cycle")
        train_docs,eval_docs,replay_metrics=self._sample_rehearsal(new_docs)
        train_corpus=self._corpus(train_docs,self.root/"knowledge")
        eval_corpus=self._corpus(eval_docs,self.root/"evaluation")
        doc_texts=[d.text for d in new_docs]; added=parent_tokenizer.grow(doc_texts,max_new_vocab); added+=parent_tokenizer.grow_characters(doc_texts); added+=parent_tokenizer.grow_ngrams(doc_texts,max_new_ngrams)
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
            data=SequenceDataset(stage_items,model.config.max_seq_len); history=[]
            weight=getattr(stage,"weight",1.0)
            for _ in range(max(1,int(steps//20*weight))):
                history.append(trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=None))
            trained_domains.update(stage.domains)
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
        uncovered_domains=sorted({document.domain for document in train_docs}-trained_domains)
        for domain in uncovered_domains:
            domain_docs=[document for document in train_docs if document.domain==domain]
            domain_corpus=self._corpus(domain_docs,self.root/"knowledge-unmapped"/domain)
            domain_items=sequences(domain_corpus,parent_tokenizer,model.config.max_seq_len,cache=encoded_cache)
            if not domain_items: continue
            data=SequenceDataset(domain_items,model.config.max_seq_len)
            history=[trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=None) for _ in range(max(1,steps//20))]
            domain_metrics[f"archive:{domain}"]={"train_loss":sum(history)/len(history),"sequences":len(domain_items),"documents":len(domain_docs)}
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
        metrics={"stage":"cycle","train_loss":sum(stage_losses)/max(len(stage_losses),1),"eval_loss":eval_loss,"eval_by_domain":domain_eval,"vocab_size":len(parent_tokenizer.vocab),"parameters":model.parameter_count(),"input_documents":len(new_corpus),"corpus_documents":len(self.replay),"new_documents":len(new_docs),"new_tokens":added,"domains":domain_metrics,"generation":genome.generation,"round":genome.generation,**replay_metrics}; metrics.update(benchmark(model,parent_tokenizer,trainer.device)); genome.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,genome,parent_tokenizer,trainer.optimizer,trainer.scheduler,{"stage":"cycle","metrics":metrics},training_step=trainer.step); save_report(self.root/f"report-{genome.organism_id}.json",metrics); self._set_current(genome.organism_id); return model,genome,metrics
    def mature(self,parent_id,steps=50):
        model,genome,tokenizer,training=self.store.load_generation(parent_id,self.device)
        replay_docs,validation_docs,replay_metrics=self._sample_rehearsal()
        corpus=self._corpus(replay_docs,self.root/"replay-train")
        data=SequenceDataset(sequences(corpus,tokenizer,model.config.max_seq_len),model.config.max_seq_len)
        trainer=Trainer(model); self._restore_training(trainer,training,model,model)
        history=[trainer.train_epoch(data,batch_size=trainer.batch_size,max_batches=None) for _ in range(max(1,steps//20))]
        child=Genome(self._new_id(),genome.organism_id,genome.generation,dict(genome.architecture),tokenizer.revision,genome.datasets.copy(),genome.mutations.copy())
        metrics={"stage":"mature","maturation_loss":sum(history)/len(history),"parameters":model.parameter_count(),"generation":child.generation,"round":child.generation,**replay_metrics}
        grounded=GroundedKnowledge(Path(__file__).resolve().parents[2]); pair_train,pair_eval=grounded.split_semantic_pairs()
        if len(pair_train)>=2 and len(pair_eval)>=2:
            association_loss=trainer.train_semantic_pairs(pair_train,tokenizer,epochs=2,batch_size=min(16,max(2,trainer.batch_size)),max_batches=12); association_eval=trainer.evaluate_semantic_pairs(pair_eval,tokenizer)
            metrics.update({"association_loss":association_loss,"association_eval_loss":association_eval["loss"],"association_top1":association_eval["top1"],"association_validation_pairs":association_eval["pairs"]})
            print(f"[meaning:dialogue] stage=mature train_loss={association_loss:.4f} validation_loss={association_eval['loss']:.4f} top1={association_eval['top1']:.4f} train_pairs={len(pair_train)} validation_pairs={association_eval['pairs']}",flush=True)
        child.metrics.setdefault("history",[]).append(metrics); self.store.save_generation(model,child,tokenizer,trainer.optimizer,trainer.scheduler,{"stage":"mature","metrics":metrics},training_step=trainer.step)
        save_report(self.root/f"report-{child.organism_id}.json",metrics)
        self._set_current(child.organism_id)
        return model,child,metrics
    def grow(self,parent_id,mutation):
        return self._grow_from(parent_id,mutation)
    def grow_current(self,mutation=None):
        current=self.current_id()
        if current is None: raise RuntimeError("Nenhum organismo atual. Execute genesis primeiro.")
        return self._grow_from(current,mutation)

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
        if mode not in {"layers","moe"}:
            raise ValueError("Crescimento validado aceita mode='layers' ou 'moe'; largura e cabeças ainda não preservam a função.")
        delta=int(mutation.get("delta",1))
        if delta<1:
            raise ValueError("O crescimento precisa adicionar pelo menos uma camada.")

        arch=dict(genome.architecture)
        previous_layers=arch.get("n_layers",1)
        layer_limit=max(previous_layers,int(mutation.get("max_layers",self.max_layers)))
        arch["n_layers"]=min(previous_layers+delta,layer_limit)
        arch["vocab_size"]=len(tokenizer.vocab)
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
            self.last_growth_result={"accepted":False,"reason":"limite_de_camadas","parent_id":parent_id}
            return model,genome,tokenizer

        grown=OrganismModel(**arch).to(self.device)
        old_state=model.state_dict(); new_state=grown.state_dict()
        for key in new_state:
            if key in old_state and new_state[key].shape==old_state[key].shape:
                new_state[key].copy_(old_state[key])
        grown.load_state_dict(new_state)
        for layer_index in range(previous_layers,arch["n_layers"]):
            OrganismModel.initialize_identity_block(grown.blocks[layer_index])

        train_docs,validation_docs,replay_metrics=self._sample_rehearsal()
        preservation_error=self._growth_probe_error(model,grown,tokenizer,train_docs or validation_docs)
        before=self._evaluate_domains(model,tokenizer,validation_docs)
        training_corpus=self._corpus(train_docs,self.root/"growth-replay")
        train_items=sequences(training_corpus,tokenizer,grown.config.max_seq_len)
        trainer=Trainer(grown,device=self.device)
        self._restore_training(trainer,training,model,grown)

        if train_items:
            prefixes=tuple(f"blocks.{index}." for index in range(previous_layers,arch["n_layers"]))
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

        after,expert_routing=self._evaluate_domains(grown,tokenizer,validation_docs,capture_routing=True)
        accepted,quality=self._growth_quality(before,after)
        if not validation_docs:
            accepted=False
            quality="sem_documentos_de_validacao"
        if preservation_error>1e-5:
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
            print(f"[grow] aceito: {previous_layers}->{arch['n_layers']} camadas; replay={len(train_docs)}; erro_identidade={preservation_error:.2e}",flush=True)
            return grown,child,tokenizer
        print(f"[grow] rejeitado; checkpoint atual preservado ({quality})",flush=True)
        return model,genome,tokenizer
    def evolve_cycles(self,data_paths,cycles=3,steps=100,grow_every=1):
        model,genome,tokenizer=self.genesis(data_paths); results=[{"id":genome.organism_id,"generation":0,"parameters":model.parameter_count()}]
        for i in range(cycles):
            model,genome,metrics=self.cycle(genome.organism_id,data_paths,steps=steps)
            results.append({"id":genome.organism_id,"generation":genome.generation,"parameters":metrics["parameters"],"eval_loss":metrics["eval_loss"]})
            if grow_every and (i+1)%grow_every==0 and i+1<cycles:
                model,genome,tokenizer=self.grow_current({"mode":"moe","delta":1})
                results.append({"stage":"growth",**self.last_growth_result,"id":genome.organism_id,"generation":genome.generation,"parameters":model.parameter_count()})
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
                model,genome,tokenizer=self.grow_current({"mode":"moe","delta":1}); current=genome.organism_id
                results.append({"stage":"growth",**self.last_growth_result,"id":current,"generation":genome.generation,"parameters":model.parameter_count()})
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
                model,genome,tokenizer=self.grow_current({"mode":"moe","delta":1}); current=genome.organism_id
                growth=self.last_growth_result
                print(f"[grow] accepted={growth.get('accepted',False)} layers={model.config.n_layers} params={model.parameter_count()} gen={genome.generation}",flush=True)
                results.append({"stage":"growth",**growth,"id":current,"generation":genome.generation,"parameters":model.parameter_count()})
                if max_cycles is None and len(results)>300: del results[:-300]
            i+=1
        return results
