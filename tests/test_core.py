import json
import tempfile
from pathlib import Path

import pytest
import torch

from organism.cognition.dialogue import ChatSession
from organism.core.lifecycle import Lifecycle
from organism.core.organism import OrganismFactory
from organism.knowledge.corpus import Corpus, Document
from organism.knowledge.curriculum import DEFAULT_CURRICULUM, RETIRED_DOMAINS, RETIRED_EXTERNAL_DOMAINS, curriculum_paths
from organism.knowledge.tokenizer import Tokenizer
from organism.learning.replay import ReplayBuffer, ShardedReplay
from organism.learning.trainer import SequenceDataset, Trainer, sequences
from organism.neural.model import OrganismModel
from organism.storage.checkpoints import CheckpointStore


def test_model_forward_generate():
    model = OrganismModel(vocab_size=20, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16)
    x = torch.randint(0, 20, (2, 8))
    logits, loss = model(x, x)
    assert logits.shape == (2, 8, 20) and loss is not None
    assert len(model.generate([1, 2, 3], max_new=3)) == 3


def test_tokenizer_roundtrip():
    tokenizer = Tokenizer()
    tokenizer.grow(["o gato come peixe"], 10)
    tokenizer.grow_characters(["o gato come peixe"])
    assert "gato" in tokenizer.decode(tokenizer.encode("o gato"))


def test_tokenizer_subword_fallback():
    tokenizer = Tokenizer()
    docs = ["a fotossintese produz oxigenio"] * 3
    tokenizer.grow(docs, 100)
    tokenizer.grow_characters(docs)
    tokenizer.grow_ngrams(docs, 200)
    assert tokenizer.vocab["<unk>"] not in tokenizer.encode("fotossintese")


def test_curriculum_paths():
    paths = curriculum_paths("data/curriculum")
    assert "matematica" in paths and "ciencias" in paths


def test_curriculum_prioritizes_livros_and_wikipedia_dump():
    names = [stage.name for stage in DEFAULT_CURRICULUM]
    domains = {domain for stage in DEFAULT_CURRICULUM for domain in stage.domains}
    assert "knowledge" in names
    assert "programacao" not in names
    assert "infra_redes" not in names
    assert "livros" in names
    assert domains.isdisjoint(RETIRED_DOMAINS)
    livros_stage = next(stage for stage in DEFAULT_CURRICULUM if stage.name == "livros")
    assert livros_stage.weight >= 1.5
    assert (Path("organism/knowledge") / "wikidump.py").exists()
    assert "wikipedia" not in RETIRED_EXTERNAL_DOMAINS
    assert not (Path("data/curriculum/programacao/00_fundamentos.md")).exists()
    assert not (Path("data/curriculum/infra_redes/00_fundamentos_de_rede.md")).exists()


def test_rehearsal_filters_retired_external_domains_and_includes_livros(tmp_path):
    lifecycle = Lifecycle(tmp_path / "runs", replay_sample_size=20)
    tokenizer = Tokenizer()
    docs = [
        Document(f"artigo externo aurora numero {i} sobre assunto variado", f"aurora_{i}.txt", "aurora")
        for i in range(40)
    ]
    docs.extend(
        Document(f"documento tecnico programacao numero {i} retirado do curriculo", f"prog_{i}.txt", "programacao")
        for i in range(10)
    )
    docs.extend(
        Document(f"documento tecnico infra numero {i} retirado do curriculo", f"infra_{i}.txt", "infra_redes")
        for i in range(10)
    )
    docs.extend(
        Document(f"capitulo de livro do drive numero {i} com conteudo novo", f"livro_{i}.txt", "livros")
        for i in range(6)
    )
    docs.extend(
        Document(f"exemplo de dialogo numero {i} em portugues claro", f"diag_{i}.txt", "dialogo")
        for i in range(4)
    )
    corpus = Corpus(tmp_path)
    corpus.documents = docs
    lifecycle.replay.add(corpus, "cycle", tokenizer)
    train_docs, val_docs, stats = lifecycle._sample_rehearsal(new_documents=docs[-10:], tokenizer=tokenizer)
    assert all(doc.domain not in RETIRED_DOMAINS for doc in train_docs)
    assert all(doc.domain not in RETIRED_DOMAINS for doc in val_docs)
    assert stats["replay_domain_counts"].get("livros", 0) >= 1
    assert stats["training_documents_available"] <= 10


def test_windows_app_command_fits_low_res():
    import tkinter as tk
    from tools.windows_app import OrganismApp

    try:
        app = OrganismApp()
    except tk.TclError:
        pytest.skip("Sem display grafico para testar Tkinter")
    try:
        for size in ("680x460", "800x600", "1040x740"):
            app.geometry(size)
            app.update()
            win_right = app.winfo_rootx() + app.winfo_width()
            win_bottom = app.winfo_rooty() + app.winfo_height()
            for btn in (app.continuous_button, app.run_button, app.stop_button):
                assert btn.winfo_ismapped()
                assert btn.winfo_width() >= btn.winfo_reqwidth() - 1
                assert btn.winfo_height() >= btn.winfo_reqheight() - 1
                assert btn.winfo_rootx() >= app.winfo_rootx()
                assert btn.winfo_rooty() >= app.winfo_rooty()
                assert btn.winfo_rootx() + btn.winfo_width() <= win_right
                assert btn.winfo_rooty() + btn.winfo_height() <= win_bottom
        assert "knowledge" in app.curriculum_labels
        assert "programacao" not in app.curriculum_labels
        assert "infra_redes" not in app.curriculum_labels
        app.vars["epub_dir"].set(str(Path("data/curriculum")))
        cmd = app._build_command(continuous=False)
        for flag in ("--hf-dataset", "--wiki-dump", "--wiki-topics", "--technical-per-cycle", "--no-technical-sources"):
            assert flag not in cmd
        assert "--epub-dir" in cmd and "--epub-per-cycle" in cmd and "--epub-max-chars" in cmd
    finally:
        app.destroy()


def test_primary_curriculum_enriches_early_dialogue():
    paths = curriculum_paths("data/curriculum")
    dialogue_texts = [path.read_text(encoding="utf-8") for path in paths["dialogo"] if path.suffix == ".md"]
    qa_count = sum(text.count("Pergunta:") for text in dialogue_texts)
    assert qa_count >= 160
    assert "03_conversa_compreensivel.md" in {path.name for path in paths["dialogo"]}
    assert "04_perguntas_e_respostas.md" in {path.name for path in paths["linguagem"]}
    assert "04_compreensao_em_contexto.md" in {path.name for path in paths["semantica"]}
    assert DEFAULT_CURRICULUM[0].name == "foundation"
    assert DEFAULT_CURRICULUM[-1].name == "dialogue"
    assert DEFAULT_CURRICULUM[-1].weight > DEFAULT_CURRICULUM[-2].weight


def test_replay_buffer():
    with tempfile.TemporaryDirectory() as directory:
        buffer = ReplayBuffer(Path(directory))
        buffer.entries = [{"text": "teste", "source": "x", "domain": "matematica"}]
        buffer.save()
        loaded = ReplayBuffer.load(Path(directory))
        assert len(loaded) == 1
        many_entries = [{"text": f"documento {i}", "source": "arquivo", "domain": "geral"} for i in range(20001)]
        archive = ReplayBuffer(Path(directory) / "large", many_entries)
        assert archive.max_entries is None and len(archive) == 20001


def test_growth_and_lineage_preserve_function():
    with tempfile.TemporaryDirectory() as directory:
        store = CheckpointStore(Path(directory))
        factory = OrganismFactory(store)
        model, genome, tokenizer = factory.genesis(
            {"vocab_size": 10, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32, "max_seq_len": 16, "dropout": 0.0},
            ["um dois tres"],
        )
        child, child_genome, _ = factory.evolve(genome.organism_id, {"mode": "layers", "delta": 1})
        assert child_genome.generation == 1
        assert child_genome.parent_id == genome.organism_id
        assert child.config.n_layers == 2
        model.eval()
        child.eval()
        x = torch.tensor([tokenizer.encode("um dois")[:-1]])
        with torch.no_grad():
            parent_logits, _ = model(x)
            child_logits, _ = child(x)
        torch.testing.assert_close(parent_logits, child_logits, atol=1e-6, rtol=1e-6)
        with pytest.raises(FileExistsError):
            store.save_generation(model, genome, tokenizer)


def test_moe_layer_preserves_parent_function_and_trains_router():
    torch.manual_seed(7)
    parent = OrganismModel(vocab_size=32, d_model=16, n_heads=2, n_layers=1, d_ff=32, max_seq_len=16, dropout=0.0)
    grown = OrganismModel(
        vocab_size=32,
        d_model=16,
        n_heads=2,
        n_layers=2,
        d_ff=32,
        max_seq_len=16,
        dropout=0.0,
        moe_layers=[1],
        num_experts=4,
        moe_top_k=2,
    )
    state = grown.state_dict()
    for name, value in parent.state_dict().items():
        if name in state and state[name].shape == value.shape:
            state[name].copy_(value)
    grown.load_state_dict(state)
    OrganismModel.initialize_identity_block(grown.blocks[1])
    parent.eval()
    grown.eval()
    x = torch.randint(1, 32, (2, 12))
    with torch.no_grad():
        expected, _ = parent(x)
        actual, _ = grown(x)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)

    grown.reset_moe_routing_stats()
    grown.train()
    _, loss = grown(x, x)
    loss.backward()
    metrics = grown.moe_routing_metrics()
    route = metrics["1"]
    assert route["active_experts"] >= 2
    assert sum(route["expert_load"]) == pytest.approx(1.0)
    assert torch.count_nonzero(grown.blocks[1].mlp.router.weight.grad) > 0
    grown.eval()
    assert len(grown.generate(x[0].tolist(), max_new=2, top_k=10)) == 2


def test_single_organism_cycle_creates_immutable_child():
    with tempfile.TemporaryDirectory() as directory:
        lifecycle = Lifecycle(directory)
        lifecycle.genesis(["data/curriculum"])
        parent_id = lifecycle.current_id()
        _, child, metrics = lifecycle.cycle(parent_id, ["data/curriculum"], steps=10)
        assert child.organism_id != parent_id
        assert child.parent_id == parent_id
        assert lifecycle.current_id() == child.organism_id
        assert lifecycle.store.load_generation(parent_id)[1].organism_id == parent_id
        assert 0 < metrics["replay_documents_selected"] <= lifecycle.replay_sample_size
        for stage in lifecycle.curriculum_stages:
            stage_metrics = metrics["domains"].get(stage.name)
            if stage_metrics and stage_metrics.get("sequences"):
                assert stage_metrics["updates"] <= max(1, int(round(10 * stage.weight)))


def test_train_with_budget_caps_optimizer_updates():
    torch.manual_seed(13)
    model = OrganismModel(vocab_size=20, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=8)
    trainer = Trainer(model, lr=1e-3, device="cpu")
    data = SequenceDataset([[1, 2, 3, 4, 5]] * 100, max_length=8)
    lifecycle = Lifecycle.__new__(Lifecycle)
    lifecycle.epoch_max_batches = None
    loss, updates = lifecycle._train_with_budget(trainer, data, budget_steps=3, max_epochs=5)
    assert updates == 3
    assert trainer.step == 3
    assert torch.isfinite(torch.tensor(loss))


def test_chat_returns_raw_model_output_without_canned_fallback(tmp_path):
    model = OrganismModel(vocab_size=20, d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=16)
    tokenizer = Tokenizer()
    session = ChatSession("checkpoint", 1, tmp_path, model, tokenizer)
    assert not hasattr(session, "knowledge")
    assert session.reply([("user", "Oi")], max_new_tokens=0) == ""
    assert session.reply([], max_new_tokens=0) == ""


def test_genesis_report_allows_chat_checkpoint(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.md").write_text("\n\n".join(f"Documento de teste {i} com conteudo suficiente para corpus." for i in range(4)), encoding="utf-8")
    lifecycle = Lifecycle(tmp_path / "runs", architecture={"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "max_seq_len": 16, "dropout": 0.0})
    _, genome, _ = lifecycle.genesis([corpus])
    report_path = lifecycle.root / f"report-{genome.organism_id}.json"
    assert json.loads(report_path.read_text(encoding="utf-8"))["generation"] == 0
    assert ChatSession.load_latest(genome.organism_id, lifecycle.root).generation == 0
    report_path.unlink()
    assert ChatSession.load_latest(genome.organism_id, lifecycle.root).generation == 0


def test_source_key_uses_stable_drive_and_repo_keys(tmp_path, monkeypatch):
    from organism.core import paths as organism_paths
    drive = tmp_path / "drive"
    drive_file = drive / "organism" / "data" / "wikipedia" / "feed.txt"
    drive_file.parent.mkdir(parents=True)
    drive_file.write_text("drive", encoding="utf-8")
    monkeypatch.setattr(organism_paths, "drive_root", lambda: drive)
    assert organism_paths.source_key(drive_file) == "drive:organism/data/wikipedia/feed.txt"
    assert organism_paths.default_output_dir() == drive / "organism" / "runs"

    repo = tmp_path / "repo"
    repo_file = repo / "data" / "curriculum" / "sample.md"
    repo_file.parent.mkdir(parents=True)
    repo_file.write_text("repo", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(organism_paths, "drive_root", lambda: None)
    assert organism_paths.source_key(repo_file) == "repo:data/curriculum/sample.md"


def test_default_cache_dir_keeps_drive_cache_in_project(tmp_path, monkeypatch):
    from organism.core import paths as organism_paths
    drive = tmp_path / "drive"
    monkeypatch.setattr(organism_paths, "drive_root", lambda: drive)
    out = drive / "organism" / "runs"
    expected = Path(organism_paths.__file__).resolve().parents[2] / "runs" / "organism-cache"
    assert organism_paths.default_cache_dir(out) == expected
    local = tmp_path / "local" / "runs"
    assert organism_paths.default_cache_dir(local) == local
    monkeypatch.setattr(organism_paths, "drive_root", lambda: None)
    assert organism_paths.default_cache_dir(out) == out


def test_lifecycle_splits_checkpoint_root_from_cache(tmp_path):
    root = tmp_path / "drive" / "runs"
    cache = tmp_path / "local" / "cache"
    lifecycle = Lifecycle(
        root,
        cache_root=cache,
        architecture={"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "max_seq_len": 16, "dropout": 0.0},
    )
    assert lifecycle.store.root == root / "checkpoints"
    assert lifecycle.replay.root == cache / "replay"
    assert lifecycle.state_path == root / "current.json"


def test_growth_trains_new_layer_and_versions_checkpoint():
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "corpus" / "linguagem"
        corpus.mkdir(parents=True)
        paragraphs = [
            f"Documento de linguagem numero {i} explica uma frase simples e seus efeitos."
            for i in range(24)
        ]
        (corpus / "samples.md").write_text("\n\n".join(paragraphs), encoding="utf-8")
        lifecycle = Lifecycle(
            Path(directory) / "runs",
            architecture={"d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32, "max_seq_len": 32, "dropout": 0.0},
            replay_sample_size=64,
            growth_distill_batches=1,
            growth_tolerance=1e6,
        )
        _, parent_genome, _ = lifecycle.genesis([corpus.parent])
        parent_id = parent_genome.organism_id
        _, cycle_genome, _ = lifecycle.cycle(parent_id, [corpus.parent], steps=4)
        _, mature_genome, _ = lifecycle.mature(cycle_genome.organism_id, steps=1)
        assert cycle_genome.parent_id == parent_id
        assert mature_genome.parent_id == cycle_genome.organism_id
        parent, _, _, _ = lifecycle.store.load_generation(mature_genome.organism_id, lifecycle.device)
        parent_id = mature_genome.organism_id
        grown, child, _ = lifecycle.grow_current({"mode": "moe", "delta": 1})
        result = lifecycle.last_growth_result
        assert result["accepted"] is True
        assert result["identity_max_abs_error"] <= 1e-5
        assert result["distillation"]["batches"] == 1
        assert result["growth_mode"] == "moe"
        assert result["expert_routing"]["linguagem"]["1"]["active_experts"] >= 2
        assert grown.config.n_layers == 2
        assert grown.config.moe_layers == (1,)
        assert grown.parameter_count() > parent.parameter_count()
        assert child.parent_id == parent_id and child.organism_id != parent_id
        assert lifecycle.current_id() == child.organism_id
        reloaded, reloaded_genome, _, _ = lifecycle.store.load_generation(child.organism_id, lifecycle.device)
        assert reloaded_genome.organism_id == child.organism_id
        assert reloaded.config.moe_layers == (1,)
        parent_state = parent.state_dict()
        grown_state = grown.state_dict()
        for name, value in parent_state.items():
            assert torch.equal(value.cpu(), grown_state[name].cpu())
        assert torch.count_nonzero(grown.blocks[1].attn.proj.weight) > 0


def test_growth_gate_rejects_domain_regression():
    with tempfile.TemporaryDirectory() as directory:
        lifecycle = Lifecycle(directory, growth_tolerance=0.05)
        accepted, reason = lifecycle._growth_quality({"linguagem": 1.0}, {"linguagem": 1.2})
        assert not accepted and "linguagem" in reason


def test_rejected_growth_keeps_parent_current_and_candidate_auditable():
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "corpus" / "linguagem"
        corpus.mkdir(parents=True)
        paragraphs = [f"Material de teste {i} explica conceitos de linguagem com exemplos." for i in range(12)]
        (corpus / "samples.md").write_text("\n\n".join(paragraphs), encoding="utf-8")
        lifecycle = Lifecycle(
            Path(directory) / "runs",
            architecture={"d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32, "max_seq_len": 32, "dropout": 0.0},
            replay_sample_size=32,
            growth_distill_batches=1,
            growth_tolerance=0.05,
        )
        _, parent, _ = lifecycle.genesis([corpus.parent])
        def evaluate_domains(model, tokenizer, documents, max_batches=40, capture_routing=False):
            losses={"linguagem":1.0 if model.config.n_layers==1 else 1.2}
            return (losses,{}) if capture_routing else losses
        lifecycle._evaluate_domains = evaluate_domains
        _, returned_genome, _ = lifecycle.grow_current({"mode": "moe", "delta": 1})
        result = lifecycle.last_growth_result
        assert result["accepted"] is False
        assert returned_genome.organism_id == parent.organism_id
        assert lifecycle.current_id() == parent.organism_id
        assert result["candidate_id"] in lifecycle.store.registry["organisms"]


def _tiny_corpus(texts):
    corpus = Corpus(Path("data/knowledge"))
    corpus.documents = [Document(text, "amostras.txt", "linguagem") for text in texts]
    return corpus


def test_sharded_replay_persists_token_ids():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "replay"
        tokenizer = Tokenizer()
        texts = [f"documento de teste numero {i} com conteudo variado" for i in range(5)]
        replay = ShardedReplay.load(root, shard_size=3)
        replay.add(_tiny_corpus(texts), "teste", tokenizer)
        assert len(replay) == 5
        assert (root / "index.json").exists() and list((root / "shards").glob("*.jsonl"))

        loaded = ShardedReplay.load(root, shard_size=3)
        assert len(loaded) == 5
        entries = loaded.sample_entries(limit=10)
        documents = loaded.materialize(entries, tokenizer)
        assert len(documents) == 5
        by_text = {doc.text: doc for doc in documents}
        for text in texts:
            assert by_text[text].ids == tokenizer.encode(text)
        train, validation = loaded.partition()
        assert len(train) + len(validation) == 5


def test_sharded_replay_file_tracking_skips_unchanged():
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "doc.txt"
        source.write_text("primeiro documento de exemplo", encoding="utf-8")
        replay = ShardedReplay.load(Path(directory) / "replay")
        assert replay.file_changed(source)
        replay.mark_files([source])
        assert not replay.file_changed(source)
        source.write_text("primeiro documento de exemplo\n\nsegundo documento novo", encoding="utf-8")
        assert replay.file_changed(source)


def test_sharded_replay_migrates_legacy_json():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "replay"
        root.mkdir()
        entries = [{"text": f"legado {i}", "source": "velho.txt", "domain": "geral",
                    "digest": f"d{i}", "content_digest": f"c{i}"} for i in range(4)]
        (root / "replay.json").write_text(json.dumps(entries), encoding="utf-8")
        replay = ShardedReplay.load(root)
        assert len(replay) == 4
        docs = replay.materialize(replay.sample_entries(limit=10))
        assert {doc.text for doc in docs} == {f"legado {i}" for i in range(4)}


def test_sequences_use_cached_ids():
    tokenizer = Tokenizer()
    doc = Document("um dois tres quatro cinco seis", "x", "geral", ids=[1, 2, 3, 4, 5, 6, 7, 8, 9])
    corpus = Corpus(Path("data/knowledge"))
    corpus.documents = [doc]
    items = sequences(corpus, tokenizer, max_length=4)
    assert items and all(len(item) <= 5 for item in items)


def _grown_arch(parent_arch, **overrides):
    arch = dict(parent_arch)
    arch.update(overrides)
    return arch


def test_ffn_growth_preserves_function():
    torch.manual_seed(3)
    parent = OrganismModel(vocab_size=24, d_model=16, n_heads=2, n_layers=1, d_ff=8, max_seq_len=16, dropout=0.0)
    lifecycle = Lifecycle.__new__(Lifecycle)
    grown = OrganismModel(vocab_size=24, d_model=16, n_heads=2, n_layers=1, d_ff=16, max_seq_len=16, dropout=0.0)
    lifecycle._graft_same_shape(grown, parent)
    lifecycle._graft_ffn(grown, parent)
    parent.eval(); grown.eval()
    x = torch.randint(1, 24, (2, 10))
    with torch.no_grad():
        expected, _ = parent(x)
        actual, _ = grown(x)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)


def test_experts_growth_copies_router_and_experts():
    torch.manual_seed(5)
    arch = {"vocab_size": 24, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 8,
            "max_seq_len": 16, "dropout": 0.0, "moe_layers": [0], "num_experts": 2, "moe_top_k": 1}
    parent = OrganismModel(**arch)
    lifecycle = Lifecycle.__new__(Lifecycle)
    grown = OrganismModel(**_grown_arch(arch, num_experts=4))
    lifecycle._graft_same_shape(grown, parent)
    lifecycle._graft_experts(grown, parent, 2, router_margin=1.0, noise_scale=0.0)
    new_mlp = grown.blocks[0].mlp
    old_mlp = parent.blocks[0].mlp
    assert new_mlp.router.weight.shape[0] == 4
    assert len(new_mlp.experts) == 4
    assert torch.equal(new_mlp.router.weight[0], old_mlp.router.weight[0])
    for e in range(2):
        for name, value in new_mlp.experts[e].state_dict().items():
            assert torch.equal(value, old_mlp.experts[e].state_dict()[name])


def test_dmodel_growth_preserves_function():
    torch.manual_seed(11)
    arch = {"vocab_size": 24, "d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16,
            "max_seq_len": 16, "dropout": 0.0, "moe_layers": [0], "num_experts": 2, "moe_top_k": 1}
    parent = OrganismModel(**arch)
    lifecycle = Lifecycle.__new__(Lifecycle)
    grown = OrganismModel(**_grown_arch(arch, d_model=16, n_heads=4, head_tied=False))
    lifecycle._graft_dmodel(grown, parent, 2)
    parent.eval(); grown.eval()
    x = torch.randint(1, 24, (2, 10))
    with torch.no_grad():
        expected, _ = parent(x)
        actual, _ = grown(x)
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
