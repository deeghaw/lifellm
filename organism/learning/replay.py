from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import os
import random

from ..knowledge.corpus import Corpus, Document, REPLACED_DIALOGUE_REPLAY_SUFFIXES
from ..core.paths import source_key


def _entry_digest(entry: dict, field_name: str, *parts: str) -> str:
    value = entry.get(field_name)
    if value:
        return value
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def entry_content_digest(entry: dict) -> str:
    return _entry_digest(entry, "content_digest", entry.get("text", ""))


def entry_digest(entry: dict) -> str:
    return _entry_digest(entry, "digest", entry.get("source", "replay"), entry.get("text", ""))


def is_holdout_entry(entry: dict) -> bool:
    return int(entry_digest(entry)[:2], 16) % 10 == 0


def split_entries(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Stable document-level validation split over the complete archive."""
    training = [entry for entry in entries if not is_holdout_entry(entry)]
    validation = [entry for entry in entries if is_holdout_entry(entry)]
    if len(entries) >= 2 and not validation:
        validation = [min(entries, key=entry_digest)]
        validation_ids = {entry_content_digest(entry) for entry in validation}
        training = [entry for entry in entries if entry_content_digest(entry) not in validation_ids]
    elif len(entries) >= 2 and not training:
        validation = sorted(validation, key=entry_content_digest)
        training = validation[1:]
        validation = validation[:1]
    return training, validation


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


def select_stratified(
    entries: list[dict],
    limit: int = 1000,
    quotas: dict[str, int] | None = None,
    exclude_digests: set[str] | None = None,
    include_digests: set[str] | None = None,
) -> list[dict]:
    """Sample entries with domain/age balance and optional required new items."""
    excluded = exclude_digests or set()
    available = [
        (index, entry) for index, entry in enumerate(entries)
        if entry_content_digest(entry) not in excluded
    ]
    if limit <= 0 or not available:
        return []

    selected: list[dict] = []
    selected_digests: set[str] = set()
    by_domain: dict[str, list[dict]] = {}
    for _, entry in available:
        by_domain.setdefault(str(entry.get("domain", "geral")), []).append(entry)

    for domain, count in (quotas or {}).items():
        chosen = _balanced_take(by_domain.get(domain, []), min(count, limit - len(selected)))
        selected.extend(chosen)
        selected_digests.update(entry_content_digest(entry) for entry in chosen)
        if len(selected) >= limit:
            break

    if include_digests and len(selected) < limit:
        required_pairs = [
            (index, entry) for index, entry in available
            if entry_content_digest(entry) in include_digests
            and entry_content_digest(entry) not in selected_digests
        ]
        required = [entry for _, entry in required_pairs]
        chosen = _balanced_take(
            required,
            limit - len(selected),
            age_indices=[index for index, _ in required_pairs],
            archive_length=len(entries),
        )
        selected.extend(chosen)
        selected_digests.update(entry_content_digest(entry) for entry in chosen)

    remaining_pairs = [
        (index, entry) for index, entry in available
        if entry_content_digest(entry) not in selected_digests
    ]
    remaining = [entry for _, entry in remaining_pairs]
    selected.extend(_balanced_take(
        remaining,
        limit - len(selected),
        age_indices=[index for index, _ in remaining_pairs],
        archive_length=len(entries),
    ))
    random.shuffle(selected)
    return selected[:limit]


def _document_from_entry(entry: dict, ids: list[int] | None = None) -> Document:
    return Document(
        entry.get("text", ""),
        entry.get("source", "replay"),
        entry.get("domain", "geral"),
        ids=ids,
    )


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

    def add(self, corpus: Corpus, source: str, tokenizer=None):
        known = {
            entry.get("content_digest") or hashlib.sha256(entry.get("text", "").encode()).hexdigest()
            for entry in self.entries
        }
        changed = False
        for document in corpus.documents:
            if document.content_digest in known:
                continue
            entry = {
                "text": document.text,
                "source": document.source,
                "domain": document.domain,
                "origin": source,
                "digest": document.digest,
                "content_digest": document.content_digest,
            }
            if tokenizer is not None:
                entry["ids"] = tokenizer.encode(document.text)
            self.entries.append(entry)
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

    def partition(self) -> tuple[list[dict], list[dict]]:
        return split_entries(self.entries)

    def sample_entries(
        self,
        limit: int = 1000,
        quotas: dict[str, int] | None = None,
        exclude_digests: set[str] | None = None,
        include_digests: set[str] | None = None,
    ) -> list[dict]:
        return select_stratified(self.entries, limit, quotas, exclude_digests, include_digests)

    def materialize(self, entries: list[dict], tokenizer=None) -> list[Document]:
        return [_document_from_entry(entry, entry.get("ids")) for entry in entries]

    def sample_stratified(
        self,
        limit: int = 1000,
        quotas: dict[str, int] | None = None,
        exclude_digests: set[str] | None = None,
        include_digests: set[str] | None = None,
    ) -> list[Document]:
        """Sample replay with domain/age balance and optional required new items."""
        return [
            _document_from_entry(entry, entry.get("ids"))
            for entry in self.sample_entries(limit, quotas, exclude_digests, include_digests)
        ]

    def sample(self, limit: int = 1000) -> list[Document]:
        return self.sample_stratified(limit)

    def documents(self) -> list[Document]:
        return [
            _document_from_entry(entry, entry.get("ids"))
            for entry in self.entries
        ]

    def file_changed(self, path) -> bool:
        return True

    def mark_files(self, paths) -> None:
        return None

    def save(self):
        path = self.root / "replay.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.entries, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)

    def __len__(self):
        return len(self.entries)


class ShardedReplay:
    """Replay archive partitioned into JSONL shards with pre-tokenized ids.

    Token ids are append-only in the vocabulary, so ids cached at ingest time
    stay valid as the tokenizer grows. The in-memory index keeps only metadata;
    shard files hold text and token ids. Entries ingested before this store
    existed are migrated from replay.json without ids and are encoded lazily.
    """

    INDEX_NAME = "index.json"
    SHARD_DIR = "shards"
    ENTRY_FIELDS = ("text", "source", "domain", "origin", "digest", "content_digest", "ids")

    def __init__(self, root: Path | str, shard_size: int = 2000, max_entries: int | None = None):
        self.root = Path(root)
        self.shard_size = max(1, int(shard_size))
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self.file_index: dict[str, dict] = {}
        self._ids_cache: dict[str, list[int]] = {}
        self._next_shard = 0
        self._shard_offset = 0
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / self.SHARD_DIR).mkdir(exist_ok=True)

    @classmethod
    def load(cls, root: Path | str, shard_size: int = 2000, max_entries: int | None = None) -> "ShardedReplay":
        root = Path(root)
        buffer = cls(root, shard_size=shard_size, max_entries=max_entries)
        index_path = root / cls.INDEX_NAME
        if index_path.exists():
            data = json.loads(index_path.read_text(encoding="utf-8"))
            buffer.entries = data.get("entries", [])
            buffer.file_index = data.get("files", {})
            buffer._next_shard = int(data.get("next_shard", 0))
            buffer._shard_offset = int(data.get("shard_offset", 0))
            return buffer
        legacy = root / "replay.json"
        if legacy.exists():
            buffer._import_legacy(json.loads(legacy.read_text(encoding="utf-8")))
        return buffer

    def _import_legacy(self, entries: list[dict]):
        seen = set()
        records = []
        for entry in entries:
            text = entry.get("text", "")
            source = str(entry.get("source", "replay"))
            content_digest = entry.get("content_digest") or hashlib.sha256(text.encode()).hexdigest()
            if content_digest in seen:
                continue
            seen.add(content_digest)
            digest = entry.get("digest") or hashlib.sha256((source + "\0" + text).encode()).hexdigest()
            record = {field: entry.get(field) for field in self.ENTRY_FIELDS}
            record["source"] = source
            record["digest"] = digest
            record["content_digest"] = content_digest
            records.append(record)
        self._append_records(records)
        self.save()

    def _shard_path(self, name: str) -> Path:
        return self.root / self.SHARD_DIR / name

    def _append_records(self, records: list[dict]):
        shard_dir = self.root / self.SHARD_DIR
        shard_dir.mkdir(exist_ok=True)
        handle = None
        shard_name = None
        try:
            for record in records:
                if self._shard_offset >= self.shard_size or shard_name is None:
                    if handle is not None:
                        handle.close()
                    if self._shard_offset >= self.shard_size:
                        self._next_shard += 1
                        self._shard_offset = 0
                    shard_name = f"shard_{self._next_shard:05d}.jsonl"
                    handle = open(self._shard_path(shard_name), "a", encoding="utf-8")
                line = self._shard_offset
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                meta = {
                    key: record[key]
                    for key in ("digest", "content_digest", "source", "domain", "origin")
                    if record.get(key) is not None
                }
                meta["shard"] = shard_name
                meta["line"] = line
                self.entries.append(meta)
                self._shard_offset += 1
        finally:
            if handle is not None:
                handle.close()
        if self.max_entries is not None and len(self.entries) > self.max_entries:
            # Shard lines of trimmed entries become unreferenced orphans.
            self.entries = self.entries[-self.max_entries:] if self.max_entries > 0 else []

    def add(self, corpus: Corpus, source: str, tokenizer=None):
        known = {entry_content_digest(entry) for entry in self.entries}
        records = []
        for document in corpus.documents:
            if document.content_digest in known:
                continue
            record = {
                "text": document.text,
                "source": document.source,
                "domain": document.domain,
                "origin": source,
                "digest": document.digest,
                "content_digest": document.content_digest,
            }
            if tokenizer is not None:
                record["ids"] = tokenizer.encode(document.text)
            records.append(record)
            known.add(document.content_digest)
        if records:
            self._append_records(records)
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

    def prune_domains(self, domains) -> int:
        """Drop archive entries whose domain matches, e.g. retiring a curriculum track."""
        unwanted = {str(domain).casefold() for domain in domains}
        kept = [entry for entry in self.entries if str(entry.get("domain", "geral")).casefold() not in unwanted]
        removed = len(self.entries) - len(kept)
        if removed:
            self.entries = kept
            self.save()
        return removed

    def release_cache(self) -> None:
        """Drop lazily encoded token ids; shard records keep their own ids."""
        self._ids_cache.clear()

    def partition(self) -> tuple[list[dict], list[dict]]:
        return split_entries(self.entries)

    def sample_entries(
        self,
        limit: int = 1000,
        quotas: dict[str, int] | None = None,
        exclude_digests: set[str] | None = None,
        include_digests: set[str] | None = None,
    ) -> list[dict]:
        return select_stratified(self.entries, limit, quotas, exclude_digests, include_digests)

    def _read_shard_records(self, shard_name: str, wanted_lines: set[int]) -> dict[int, dict]:
        records = {}
        path = self._shard_path(shard_name)
        if not path.exists():
            return records
        with open(path, encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index in wanted_lines:
                    records[index] = json.loads(line)
                    if len(records) == len(wanted_lines):
                        break
        return records

    def materialize(self, entries: list[dict], tokenizer=None) -> list[Document]:
        by_shard: dict[str, list[dict]] = {}
        for entry in entries:
            by_shard.setdefault(entry.get("shard"), []).append(entry)
        documents = []
        for shard_name, shard_entries in by_shard.items():
            wanted = {entry["line"] for entry in shard_entries}
            records = self._read_shard_records(shard_name, wanted) if shard_name else {}
            for entry in shard_entries:
                record = records.get(entry.get("line"))
                if record is None:
                    documents.append(Document("", "replay", "geral"))
                    continue
                ids = record.get("ids")
                content_digest = record.get("content_digest") or entry_content_digest(record)
                if ids is None:
                    ids = self._ids_cache.get(content_digest)
                if ids is None and tokenizer is not None and record.get("text"):
                    ids = tokenizer.encode(record["text"])
                    self._ids_cache[content_digest] = ids
                documents.append(_document_from_entry(record, ids))
        return documents

    def documents(self, tokenizer=None) -> list[Document]:
        return self.materialize(self.entries, tokenizer)

    @staticmethod
    def file_signature(path) -> dict:
        stat = Path(path).stat()
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def file_changed(self, path) -> bool:
        try:
            signature = self.file_signature(path)
        except OSError:
            return True
        return self.file_index.get(source_key(path)) != signature

    def mark_files(self, paths):
        changed = False
        for path in paths:
            try:
                self.file_index[source_key(path)] = self.file_signature(path)
                changed = True
            except OSError:
                continue
        if changed:
            self.save()

    def save(self):
        path = self.root / self.INDEX_NAME
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({
            "entries": self.entries,
            "files": self.file_index,
            "next_shard": self._next_shard,
            "shard_offset": self._shard_offset,
            "shard_size": self.shard_size,
        }, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)

    def __len__(self):
        return len(self.entries)
