from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class CurriculumStage:
    name:str; domains:list[str]; weight:float; description:str

DEFAULT_CURRICULUM=[
    CurriculumStage("foundation",["linguagem","ptbr"],1.0,"vocabulário, gramática e frases simples"),
    CurriculumStage("semantics",["semantica","linguagem"],1.2,"relações, sinônimos e significado"),
    CurriculumStage("reasoning",["matematica","ciencias"],1.0,"aritmética, lógica e explicações"),
    CurriculumStage("dialogue",["dialogo"],1.3,"respostas, perguntas e instruções"),
    CurriculumStage("knowledge",["wikipedia","ciencias","semantica"],1.1,"conhecimento enciclopédico"),
]

def curriculum_paths(base:Path|str="data/curriculum")->dict[str,list[Path]]:
    base=Path(base); result={}
    for domain_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        result[domain_dir.name]=sorted(p for p in domain_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".txt",".md",".jsonl",".csv"})
    return result

def stage_paths(stage:CurriculumStage,base:Path|str="data/curriculum")->list[Path]:
    paths=curriculum_paths(base); result=[]
    for domain in stage.domains: result.extend(paths.get(domain,[]))
    return result
