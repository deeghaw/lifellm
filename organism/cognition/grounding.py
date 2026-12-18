from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


STOPWORDS = {
    "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "da", "das", "do", "dos",
    "e", "em", "no", "na", "nos", "nas", "ao", "aos", "por", "pelo", "pela", "com",
    "que", "qual", "quais", "quem", "quando", "onde", "como", "porque", "entao", "para",
    "sobre", "entre", "me", "te", "se", "voce", "eu", "meu", "minha", "seu", "sua",
    "pode", "posso", "devo", "devemos", "faco", "fazer", "faz", "explica", "explique",
    "explicar", "diga", "defina", "definir", "mostra", "mostre", "mostra", "quero", "preciso",
    "diferenca", "significa", "significado", "ser", "e", "sao", "foi", "tem", "ter", "ha",
}

ALIASES = {
    "falha": "erro", "falhas": "erro", "falhou": "erro", "problema": "erro", "problemas": "erro",
    "conexao": "conect", "conectar": "conect", "conectividade": "conect", "conecta": "conect",
    "configuracao": "configur", "configurar": "configur", "configura": "configur",
    "endereco": "endereco", "enderecamento": "endereco", "enderecos": "endereco",
    "demora": "lento", "demorado": "lento", "lentidao": "lento", "lenta": "lento",
    "computador": "host", "maquina": "host", "servidor": "host",
}

QA_PATTERN = re.compile(r"Pergunta\s*:\s*(.+?)\s+Resposta\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _terms(text: str) -> frozenset[str]:
    result = set()
    for token in re.findall(r"[a-z0-9]+", _plain(text)):
        if token in STOPWORDS or len(token) < 2:
            continue
        if len(token) > 5 and token.endswith("oes"):
            token = token[:-3] + "ao"
        token = ALIASES.get(token, token)
        if len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        if token not in STOPWORDS:
            result.add(token)
    return frozenset(result)


@dataclass(frozen=True)
class Evidence:
    terms: frozenset[str]
    text: str
    question: str = ""
    answer: str = ""
    title: str = "Currículo técnico"
    url: str = ""


@dataclass(frozen=True)
class Match:
    evidence: Evidence
    score: float
    overlap: int


class GroundedKnowledge:
    """Answers from curated QA pairs and retrieved technical source passages."""

    def __init__(self, project_root: Path | str):
        self.project_root = Path(project_root).resolve()
        self.questions = self._load_questions()
        self.passages = self._load_passages()

    @property
    def summary(self) -> str:
        return f"{len(self.questions)} respostas e {len(self.passages)} trechos técnicos"

    @staticmethod
    def _add_pair(target: list[Evidence], question: str, answer: str, title: str) -> None:
        question = " ".join(question.split()).strip(" .\t\r\n")
        answer = " ".join(answer.split()).strip(" .\t\r\n")
        terms = _terms(question)
        if question and answer and terms:
            target.append(Evidence(terms, answer, question, answer, title))

    def _load_questions(self) -> list[Evidence]:
        base = self.project_root / "data" / "curriculum"
        pairs: list[Evidence] = []
        for domain in ("dialogo", "programacao", "infra_redes"):
            folder = base / domain
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {".jsonl", ".md"}:
                    continue
                title = path.stem.replace("_", " ")
                raw = path.read_text(encoding="utf-8", errors="ignore")
                if path.suffix.lower() == ".jsonl":
                    for line in raw.splitlines():
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        question, answer = item.get("question", ""), item.get("answer", "")
                        if question and answer:
                            self._add_pair(pairs, str(question), str(answer), title)
                        else:
                            self._parse_qa_blocks(str(item.get("text") or item.get("content") or ""), title, pairs)
                else:
                    self._parse_qa_blocks(raw, title, pairs)

        unique: dict[tuple[frozenset[str], str], Evidence] = {}
        for pair in pairs:
            unique.setdefault((pair.terms, _plain(pair.answer)), pair)
        return list(unique.values())

    @staticmethod
    def _parse_qa_blocks(raw: str, title: str, target: list[Evidence]) -> None:
        for block in re.split(r"\n\s*\n", raw):
            match = QA_PATTERN.search(block)
            if match:
                answer = re.split(r"\n\s*#{1,6}\s", match.group(2), maxsplit=1)[0]
                GroundedKnowledge._add_pair(target, match.group(1), answer, title)

    def _load_passages(self) -> list[Evidence]:
        base = self.project_root / "data" / "curriculum"
        passages: list[Evidence] = []
        for domain in ("programacao", "infra_redes"):
            folder = base / domain
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
                    continue
                raw = path.read_text(encoding="utf-8", errors="ignore")
                title = path.stem.replace("_", " ")
                url = ""
                metadata_path = path.with_suffix(".metadata.json")
                if metadata_path.is_file():
                    try:
                        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                        title = metadata.get("title") or title
                        url = metadata.get("url") or ""
                    except (json.JSONDecodeError, OSError):
                        pass
                else:
                    title_match = re.search(r"(?m)^Fonte:\s*(.+)$", raw)
                    url_match = re.search(r"(?m)^URL:\s*(\S+)\s*$", raw)
                    if title_match:
                        title = title_match.group(1).strip()
                    if url_match:
                        url = url_match.group(1).strip()

                raw = re.sub(r"(?m)^#{1,6}\s*", "", raw)
                raw = re.sub(r"(?m)^(?:Fonte|URL):.*$", "", raw)
                raw = re.sub(r"`([^`]+)`", r"\1", raw)
                candidates = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Þ0-9`])|\n+", raw)
                for candidate in candidates:
                    text = " ".join(candidate.split()).strip(" -*\t\r\n")
                    terms = _terms(text)
                    if len(terms) >= 7 and 60 <= len(text) <= 700:
                        passages.append(Evidence(terms, text, title=title, url=url))
        return passages

    @staticmethod
    def _rank(query: str, evidence: list[Evidence]) -> Match | None:
        query_terms = _terms(query)
        if not query_terms:
            return None
        best = None
        for item in evidence:
            common = query_terms.intersection(item.terms)
            if not common:
                continue
            coverage = len(common) / len(query_terms)
            precision = len(common) / len(item.terms)
            score = (2 * coverage * precision / (coverage + precision)) if coverage + precision else 0.0
            if query_terms == item.terms:
                score = 1.0
            match = Match(item, score, len(common))
            if best is None or (match.score, match.overlap) > (best.score, best.overlap):
                best = match
        return best

    def answer(self, query: str) -> str | None:
        qa_match = self._rank(query, self.questions)
        if qa_match and (
            qa_match.score >= 0.72 and qa_match.overlap >= 2
            or _terms(query) == qa_match.evidence.terms
        ):
            return qa_match.evidence.answer

        passage_match = self._rank(query, self.passages)
        if passage_match and passage_match.score >= 0.32 and passage_match.overlap >= 2:
            evidence = passage_match.evidence
            citation = f"Fonte: {evidence.title}"
            if evidence.url:
                citation += f" — {evidence.url}"
            return f"No material técnico, encontrei: {evidence.text}\n\n{citation}"
        return None
