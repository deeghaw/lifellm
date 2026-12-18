from __future__ import annotations

import json
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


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

    def __init__(self, project_root: Path | str, model=None, tokenizer=None, semantic_top1: float = 0.0):
        self.project_root = Path(project_root).resolve()
        self.questions = self._load_questions()
        self.semantic_records = self._semantic_records()
        self.semantic_pairs = [(questions, answer_terms) for questions, answer_terms, _ in self.semantic_records]
        self.passages = self._load_passages()
        self.model = model
        self.tokenizer = tokenizer
        self.semantic_top1 = semantic_top1
        self.semantic_enabled = model is not None and tokenizer is not None and semantic_top1 >= 0.2
        self.semantic_answer_vectors = self._encode_answers() if self.semantic_enabled else None

    @property
    def summary(self) -> str:
        status = f"associação {self.semantic_top1:.0%}" if self.semantic_enabled else "associação em formação"
        return f"{status} · {len(self.questions)} perguntas · {len(self.passages)} trechos"

    def _semantic_records(self) -> list[tuple[list[str], str, str]]:
        by_answer: dict[str, list[Evidence]] = {}
        for item in self.questions:
            by_answer.setdefault(_plain(item.answer), []).append(item)
        pairs = []
        for items in by_answer.values():
            questions = {" ".join(sorted(item.terms)) for item in items if item.terms}
            variants = sorted(questions, key=lambda text: (len(text.split()), text))
            canonical = min(items, key=lambda item: (len(item.terms), len(item.question)))
            answer_terms = " ".join(sorted(_terms(canonical.answer)))
            if variants and answer_terms:
                pairs.append((variants, answer_terms, canonical.answer))
        return sorted(pairs, key=lambda pair: pair[0][0])

    def split_semantic_pairs(self, validation_modulus: int = 5) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        train, validation = [], []
        for questions, answer, answer_text in self.semantic_records:
            key = hashlib.sha256((_plain(questions[0]) + "\0" + _plain(answer_text)).encode("utf-8")).digest()[0]
            (validation if key % validation_modulus == 0 else train).append((questions, answer))
        if len(validation) < 2 and len(train) > 4:
            validation.extend(train[-2:]); del train[-2:]
        return train, validation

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

    def _vector(self, text: str):
        tokens = " ".join(sorted(_terms(text)))
        if not tokens:
            return None
        ignored={self.tokenizer.vocab.get(token,0) for token in ("<pad>","<bos>","<eos>","<unk>","<wb>")}
        ids=[item for item in self.tokenizer.encode(tokens) if item not in ignored]
        if not ids:
            return None
        device=next(self.model.parameters()).device
        with torch.no_grad():
            values=self.model.embed(torch.tensor(ids,dtype=torch.long,device=device)).mean(dim=0)
            return F.normalize(values.float(),dim=0)

    def _encode_answers(self):
        vectors=[]; answers=[]
        for _,answer_terms,answer_text in self.semantic_records:
            vector=self._vector(answer_terms)
            if vector is not None:
                vectors.append(vector); answers.append(answer_text)
        return (torch.stack(vectors),answers) if vectors else None

    def _semantic_answer(self, query: str) -> str | None:
        if not self.semantic_enabled or self.semantic_answer_vectors is None:
            return None
        vector=self._vector(query)
        if vector is None:
            return None
        vectors,answers=self.semantic_answer_vectors
        similarities=vectors@vector
        top=min(2,len(answers))
        values,indices=torch.topk(similarities,k=top)
        best=float(values[0]); margin=best-float(values[1]) if top>1 else 1.0
        if best>=0.68 and (margin>=0.035 or best>=0.9):
            return answers[int(indices[0])]
        return None

    def answer(self, query: str) -> str | None:
        qa_match = self._rank(query, self.questions)
        if qa_match and (
            qa_match.score >= 0.72 and qa_match.overlap >= 2
            or _terms(query) == qa_match.evidence.terms
        ):
            return qa_match.evidence.answer

        semantic_answer=self._semantic_answer(query)
        if semantic_answer:
            return semantic_answer

        passage_match = self._rank(query, self.passages)
        if passage_match and passage_match.score >= 0.32 and passage_match.overlap >= 2:
            evidence = passage_match.evidence
            citation = f"Fonte: {evidence.title}"
            if evidence.url:
                citation += f" — {evidence.url}"
            return f"No material técnico, encontrei: {evidence.text}\n\n{citation}"
        return None
