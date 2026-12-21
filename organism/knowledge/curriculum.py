from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    domains: list[str]
    weight: float
    description: str


# External web/dataset tracks retired in favor of the Drive books curriculum.
# "wikipedia" voltou a ser uma fonte ativa via dump XML local (sem API/rate limit).
RETIRED_EXTERNAL_DOMAINS = frozenset({"aurora", "fineweb"})
RETIRED_CURRICULUM_DOMAINS = frozenset({"programacao", "infra_redes"})
RETIRED_DOMAINS = RETIRED_EXTERNAL_DOMAINS | RETIRED_CURRICULUM_DOMAINS

# Primary language stages come first so basic comprehension is formed early;
# Drive books (livros) absorb rapidly before dialogue closes the cycle with
# the largest weight, keeping conversation fresh.
DEFAULT_CURRICULUM = [
    CurriculumStage("foundation", ["linguagem", "ptbr"], 1.0, "vocabulário, gramática, perguntas e respostas simples em português"),
    CurriculumStage("semantics", ["semantica", "linguagem"], 1.2, "relações, sinônimos, contexto e significado em diálogo"),
    CurriculumStage("reasoning", ["raciocinio", "matematica", "ciencias"], 1.0, "aritmética contextual, silogismos, analogias e lógica"),
    CurriculumStage("knowledge", ["wikipedia"], 1.2, "conhecimento geral absorvido do dump da Wikipédia"),
    CurriculumStage("livros", ["livros"], 2.2, "leitura acelerada do acervo EPUB da pasta do Drive"),
    CurriculumStage("dialogue", ["dialogo"], 2.8, "prática intensiva de conversação compreensível em português"),
]


def ordered_curriculum(names: list[str] | None = None) -> list[CurriculumStage]:
    """Return stages in the requested order, followed by any omitted stages."""
    if not names:
        return list(DEFAULT_CURRICULUM)
    by_name = {stage.name: stage for stage in DEFAULT_CURRICULUM}
    if len(names) != len(set(names)):
        raise ValueError("A sequencia curricular nao pode repetir etapas.")
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"Etapas curriculares desconhecidas: {', '.join(unknown)}")
    return [by_name[name] for name in names] + [
        stage for stage in DEFAULT_CURRICULUM if stage.name not in names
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
