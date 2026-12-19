from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import os
import random

from ..knowledge.corpus import Corpus, Document, REPLACED_DIALOGUE_REPLAY_SUFFIXES


@dataclass
class ReplayBuffer:
    root: Path
    entries: list[dict] = field(default_factory=list)
    # None retains all unique documents. A finite cap is available for callers
    # that explicitly prefer bounded storage.
    max_entries: int | None = None

    def __post_init__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        original = self.entries
        normalized = []
        seen = set()
        for entry in original:
            text = entry.get("text", "")
            source = str(entry.get("source", "replay"))
            digest = entry.get("digest") or hashlib.sha256((source + "\0" + text).encode()).hexdigest()
            content_digest = entry.get("content_digest") or hashlib.sha256(text.encode()).hexdigest()
            if content_digest in seen:
                continue
            seen.add(content_digest)
            normalized.append({**entry, "source": source, "digest": digest, "content_digest": content_digest})
        if self.max_entries is not None:
            normalized = normalized[-self.max_entries:] if self.max_entries > 0 else []
        self.entries = normalized
        if self.entries != original:
            self.save()

    @classmethod
    def load(cls, root: Path | str) -> "ReplayBuffer":
        root = Path(root)
        path = root / "replay.json"
        if path.exists():
            return cls(root, json.loads(path.read_text(encoding="utf-8")))
        return cls(root)

    def add(self, corpus: Corpus, source: str):
        known = {
            entry.get("content_digest") or hashlib.sha256(entry.get("text", "").encode()).hexdigest()
            for entry in self.entries
        }
        changed = False
        for document in corpus.documents:
            if document.content_digest in known:
                continue
            self.entries.append({
                "text": document.text,
                "source": document.source,
                "domain": document.domain,
                "origin": source,
                "digest": document.digest,
                "content_digest": document.content_digest,
            })
            known.add(document.content_digest)
            changed = True
        if self.max_entries is not None and len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:] if self.max_entries > 0 else []
            changed = True
        if changed:
            self.save()

    def prune_legacy_dialogue(self) -> int:
        suffixes = tuple(suffix.casefold() for suffix in REPLACED_DIALOGUE_REPLAY_SUFFIXES)
        kept = [
            entry for entry in self.entries
            if not any(
                str(entry.get("source", "")).replace("\\", "/").casefold().endswith(suffix)
                for suffix in suffixes
            )
        ]
        removed = len(self.entries) - len(kept)
        if removed:
            self.entries = kept
            self.save()
        return removed

    @staticmethod
    def _balanced_take(entries: list[dict], limit: int, age_indices=None, archive_length=None) -> list[dict]:
        """Sample round-robin across domains and older/newer archive halves."""
        if limit <= 0 or not entries:
            return []
        if len(entries) <= limit:
            return entries.copy()

        midpoint = (archive_length if archive_length is not None else len(entries)) // 2
        buckets: dict[tuple[str, int], list[dict]] = {}
        for offset, entry in enumerate(entries):
            archive_index = age_indices[offset] if age_indices is not None else offset
            age = 0 if archive_index < midpoint else 1
            domain = str(entry.get("domain", "geral"))
            buckets.setdefault((domain, age), []).append(entry)

        keys = list(buckets)
        random.shuffle(keys)
        for bucket in buckets.values():
            random.shuffle(bucket)

        selected = []
        while len(selected) < limit:
            progressed = False
            for key in keys:
                if buckets[key] and len(selected) < limit:
                    selected.append(buckets[key].pop())
                    progressed = True
            if not progressed:
                break
        return selected

    def sample_stratified(
        self,
        limit: int = 1000,
        quotas: dict[str, int] | None = None,
        exclude_digests: set[str] | None = None,
        include_digests: set[str] | None = None,
    ) -> list[Document]:
        """Sample replay with domain/age balance and optional required new items."""
        excluded = exclude_digests or set()
        available = [
            (index, entry) for index, entry in enumerate(self.entries)
            if entry.get("content_digest") not in excluded
        ]
        if limit <= 0 or not available:
            return []

        selected: list[dict] = []
        selected_digests: set[str] = set()
        by_domain: dict[str, list[dict]] = {}
        for _, entry in available:
            by_domain.setdefault(str(entry.get("domain", "geral")), []).append(entry)

        for domain, count in (quotas or {}).items():
            chosen = self._balanced_take(by_domain.get(domain, []), min(count, limit - len(selected)))
            selected.extend(chosen)
            selected_digests.update(entry.get("content_digest") for entry in chosen)
            if len(selected) >= limit:
                break

        if include_digests and len(selected) < limit:
            required_pairs = [
                (index, entry) for index, entry in available
                if entry.get("content_digest") in include_digests
                and entry.get("content_digest") not in selected_digests
            ]
            required = [entry for _, entry in required_pairs]
            chosen = self._balanced_take(
                required,
                limit - len(selected),
                age_indices=[index for index, _ in required_pairs],
                archive_length=len(self.entries),
            )
            selected.extend(chosen)
            selected_digests.update(entry.get("content_digest") for entry in chosen)

        remaining_pairs = [
            (index, entry) for index, entry in available
            if entry.get("content_digest") not in selected_digests
        ]
        remaining = [entry for _, entry in remaining_pairs]
        selected.extend(self._balanced_take(
            remaining,
            limit - len(selected),
            age_indices=[index for index, _ in remaining_pairs],
            archive_length=len(self.entries),
        ))
        random.shuffle(selected)
        return [
            Document(entry["text"], entry.get("source", "replay"), entry.get("domain", "geral"))
            for entry in selected[:limit]
        ]

    def sample(self, limit: int = 1000) -> list[Document]:
        return self.sample_stratified(limit)

    def documents(self) -> list[Document]:
        return [
            Document(entry["text"], entry.get("source", "replay"), entry.get("domain", "geral"))
            for entry in self.entries
        ]

    def save(self):
        path = self.root / "replay.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.entries, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)

    def __len__(self):
        return len(self.entries)
