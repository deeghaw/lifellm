from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch

from ..knowledge.tokenizer import Tokenizer
from ..neural.model import OrganismModel
from ..storage.checkpoints import Genome
from .grounding import GroundedKnowledge


class ChatSession:
    """Keeps a grounded curriculum index available for repeated chat turns."""

    def __init__(self, checkpoint_id: str, generation: int, root: Path, model, tokenizer, semantic_top1: float):
        self.checkpoint_id = checkpoint_id
        self.generation = generation
        self.root = root.resolve()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.knowledge = GroundedKnowledge(Path(__file__).resolve().parents[2], model, tokenizer, semantic_top1)

    @classmethod
    def load_latest(cls, checkpoint_id: str, root: str | Path = "runs/organism", device: str | None = None):
        """Load a stable, fully reported generation while training may still be running."""
        root = Path(root).resolve()
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_dir = root / "checkpoints" / checkpoint_id
        report_path = root / f"report-{checkpoint_id}.json"
        paths = (checkpoint_dir / "genome.json", checkpoint_dir / "tokenizer.json", checkpoint_dir / "model.pt")
        last_error = None

        for _ in range(12):
            try:
                report_before = json.loads(report_path.read_text(encoding="utf-8"))
                before = tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
                genome = Genome.load(paths[0])
                tokenizer = Tokenizer.load(paths[1])
                saved_model = torch.load(paths[2], map_location=device, weights_only=False)
                model = OrganismModel(**genome.architecture).to(device)
                model.load_state_dict(saved_model["state_dict"])
                after = tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
                report_after = json.loads(report_path.read_text(encoding="utf-8"))
                reported_generation = int(report_after["generation"])
                if (
                    before == after
                    and int(report_before["generation"]) == reported_generation
                    and genome.generation == reported_generation
                    and tokenizer.revision == genome.tokenizer_revision
                ):
                    semantic_top1 = float(report_after.get("domains", {}).get("dialogue", {}).get("association_top1", 0.0))
                    return cls(checkpoint_id, reported_generation, root, model, tokenizer, semantic_top1)
                last_error = RuntimeError("o checkpoint está sendo atualizado pelo treinamento")
            except Exception as exc:
                last_error = exc
            time.sleep(0.35)

        raise RuntimeError(f"Não foi possível carregar uma geração estável do checkpoint: {last_error}")

    @staticmethod
    def _dialogue_prompt(history: list[tuple[str, str]]) -> str:
        parts = []
        for role, text in history:
            if role == "user":
                parts.append(f"Pergunta: {text}")
            elif role == "assistant":
                parts.append(f"Resposta: {text}")
        prompt = " ".join(parts).strip()
        if prompt and not prompt.endswith("Resposta:"):
            prompt += " Resposta:"
        return prompt

    def _generate_reply(self, history: list[tuple[str, str]], max_new_tokens: int) -> str:
        eos = self.tokenizer.vocab.get("<eos>")
        prompt = self._dialogue_prompt(history)
        if not prompt:
            return ""
        ids = self.tokenizer.encode(prompt)
        if eos is not None and ids and ids[-1] == eos:
            ids = ids[:-1]
        if not ids:
            return ""
        with torch.no_grad():
            generated = self.model.generate(
                ids,
                max_new=max_new_tokens,
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                repetition_penalty=1.15,
                stop_ids={eos} if eos is not None else None,
            )
        text = self.tokenizer.decode(generated).strip()
        text = re.split(r"\s+Pergunta:", text, maxsplit=1)[0].strip()
        if text.casefold().startswith("resposta:"):
            text = text.split(":", 1)[1].strip()
        return text

    def reply(self, history: list[tuple[str, str]], max_new_tokens: int = 96) -> str:
        generated = self._generate_reply(history, max_new_tokens)
        if generated:
            return generated
        recent_user_turns = [text for role, text in history if role == "user"]
        if not recent_user_turns:
            return "Escreva uma pergunta sobre programação, infraestrutura de redes ou o material do currículo."
        return "(o modelo não gerou texto para esta entrada — aumente max_new_tokens ou treine mais)"


def chat(checkpoint_id: str, message: str, device=None, root="runs/organism") -> str:
    session = ChatSession.load_latest(checkpoint_id, root, device)
    return session.reply([("user", message)])
