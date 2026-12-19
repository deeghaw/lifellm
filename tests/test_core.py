import tempfile
from pathlib import Path

import pytest
import torch

from organism.core.lifecycle import Lifecycle
from organism.core.organism import OrganismFactory
from organism.knowledge.curriculum import curriculum_paths
from organism.knowledge.tokenizer import Tokenizer
from organism.learning.replay import ReplayBuffer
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
        assert metrics["replay_documents_selected"] > 0


def test_growth_trains_new_layer_and_versions_checkpoint():
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "corpus" / "programacao"
        corpus.mkdir(parents=True)
        paragraphs = [
            f"Documento tecnico numero {i} explica uma regra de programacao e seus efeitos."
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
        assert result["expert_routing"]["programacao"]["1"]["active_experts"] >= 2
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
        accepted, reason = lifecycle._growth_quality({"programacao": 1.0}, {"programacao": 1.2})
        assert not accepted and "programacao" in reason


def test_rejected_growth_keeps_parent_current_and_candidate_auditable():
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "corpus" / "programacao"
        corpus.mkdir(parents=True)
        paragraphs = [f"Material de teste {i} explica conceitos de programacao com exemplos." for i in range(12)]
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
            losses={"programacao":1.0 if model.config.n_layers==1 else 1.2}
            return (losses,{}) if capture_routing else losses
        lifecycle._evaluate_domains = evaluate_domains
        _, returned_genome, _ = lifecycle.grow_current({"mode": "moe", "delta": 1})
        result = lifecycle.last_growth_result
        assert result["accepted"] is False
        assert returned_genome.organism_id == parent.organism_id
        assert lifecycle.current_id() == parent.organism_id
        assert result["candidate_id"] in lifecycle.store.registry["organisms"]
