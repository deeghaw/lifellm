from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    domains: list[str]
    weight: float
    description: str


# The two technical tracks receive most of the training updates in each cycle.
# General Portuguese, reasoning, and dialogue remain as supporting skills.
DEFAULT_CURRICULUM = [
    CurriculumStage("programacao", ["programacao"], 1.8, "programação em português, Python, algoritmos e engenharia de software"),
    CurriculumStage("infra_redes", ["infra_redes"], 1.8, "redes, protocolos, infraestrutura, operação e segurança defensiva"),
    CurriculumStage("foundation", ["linguagem", "ptbr"], 0.6, "vocabulário, gramática e frases simples em português"),
    CurriculumStage("semantics", ["semantica", "linguagem"], 0.6, "relações, sinônimos e significado"),
    CurriculumStage("reasoning", ["raciocinio", "matematica", "ciencias"], 0.8, "aritmética contextual, silogismos, analogias e lógica"),
    CurriculumStage("dialogue", ["dialogo"], 2.4, "prática intensiva de conversação em português para programação e redes"),
    CurriculumStage("literatura", ["livros"], 0.4, "narrativas e leitura geral como repertório complementar"),
    CurriculumStage("knowledge", ["wikipedia", "aurora", "fineweb", "livros", "ciencias", "semantica"], 0.6, "conhecimento geral como apoio ao foco técnico"),
]


def curriculum_paths(base: Path | str = "data/curriculum") -> dict[str, list[Path]]:
    base = Path(base)
    result = {}
    if not base.is_dir():
        return result
    for domain_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        result[domain_dir.name] = sorted(
            p for p in domain_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".jsonl", ".csv"}
        )
    return result


def stage_paths(stage: CurriculumStage, base: Path | str = "data/curriculum") -> list[Path]:
    paths = curriculum_paths(base)
    result = []
    for domain in stage.domains:
        result.extend(paths.get(domain, []))
    return result
