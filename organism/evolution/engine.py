from __future__ import annotations
from pathlib import Path
from ..core.lifecycle import Lifecycle

def run_generations(root:str|Path,data_paths:list[str|Path],cycles:int=3,steps:int=100,grow_every:int=1,mutation:dict|None=None,cache_root:str|Path|None=None):
    lc=Lifecycle(root,cache_root=cache_root)
    return lc.evolve_cycles(data_paths,cycles,steps,grow_every)
