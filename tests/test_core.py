import torch
from organism.neural.model import OrganismModel
from organism.knowledge.tokenizer import Tokenizer
from organism.knowledge.corpus import Corpus
from organism.knowledge.curriculum import curriculum_paths
from organism.storage.checkpoints import CheckpointStore, Genome
from organism.core.organism import OrganismFactory
from organism.learning.replay import ReplayBuffer
from organism.core.lifecycle import Lifecycle
from pathlib import Path
import tempfile

def test_model_forward_generate():
    m=OrganismModel(vocab_size=20,d_model=16,n_heads=2,n_layers=1,d_ff=32,max_seq_len=16); x=torch.randint(0,20,(2,8)); logits,loss=m(x,x); assert logits.shape==(2,8,20) and loss is not None
    ids=m.generate([1,2,3],max_new=3); assert len(ids)==3

def test_tokenizer_roundtrip():
    t=Tokenizer(); t.grow(["o gato come peixe"],10); assert "gato" in t.decode(t.encode("o gato"))

def test_curriculum_paths():
    paths=curriculum_paths("data/curriculum"); assert "matematica" in paths and "ciencias" in paths

def test_replay_buffer():
    with tempfile.TemporaryDirectory() as d:
        buffer=ReplayBuffer(Path(d)); buffer.entries=[{"text":"teste","source":"x","domain":"matematica"}]; buffer.save(); loaded=ReplayBuffer.load(Path(d)); assert len(loaded)==1

def test_growth_and_lineage():
    with tempfile.TemporaryDirectory() as d:
        store=CheckpointStore(Path(d)); f=OrganismFactory(store); m,g,t=f.genesis({"vocab_size":10,"d_model":16,"n_heads":2,"n_layers":1,"d_ff":32,"max_seq_len":16,"dropout":0.0},["um dois três"]); old=g.organism_id; child,gg,_=f.evolve(old,{"mode":"layers","delta":1}); assert gg.generation==1 and gg.parent_id==old and child.config.n_layers==2
