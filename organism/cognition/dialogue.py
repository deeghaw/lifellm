from __future__ import annotations

import json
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

    def reply(self, history: list[tuple[str, str]], max_new_tokens: int = 64) -> str:
        recent_user_turns = [text for role, text in history if role == "user"][-2:]
        query = recent_user_turns[-1].strip() if recent_user_turns else ""
        follow_up_starts = ("e no ", "e na ", "e para ", "e em ", "e nesse ", "e nessa ", "isso ", "nesse caso", "nessa situação")
        if len(recent_user_turns) > 1 and query.casefold().startswith(follow_up_starts):
            query = f"{recent_user_turns[-2]} {query}"
        if not query:
            return "Escreva uma pergunta sobre programação, infraestrutura de redes ou o material do currículo."
        answer = self.knowledge.answer(query)
        if answer:
            return answer
        return (
            "Não encontrei evidência suficiente no currículo técnico para responder com segurança. "
            "Acrescente o sistema ou protocolo envolvido, o comportamento esperado e a mensagem de erro, se houver."
        )


def chat(checkpoint_id: str, message: str, device=None, root="runs/organism") -> str:
    session = ChatSession.load_latest(checkpoint_id, root, device)
    return session.reply([("user", message)])
