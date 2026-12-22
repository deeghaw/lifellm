from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def drive_root() -> Path | None:
    """Google Drive montado localmente ou no Colab, se existir."""
    env = os.environ.get("ORGANISM_DRIVE_ROOT")
    if env:
        return Path(env)
    candidates = [Path("/content/drive/MyDrive")]
    for letter in "GHIJKLMNOPQRSTUVWXYZABCDEF":
        candidates.extend((Path(f"{letter}:/Meu Drive"), Path(f"{letter}:/My Drive")))
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def default_output_dir(fallback: str | Path = "runs/organism") -> Path:
    root = drive_root()
    return root / "organism" / "runs" if root else Path(fallback)


def default_cache_dir(output_dir: str | Path | None = None) -> Path:
    """Pasta local para caches de treino (replay, índices de arquivos).

    Quando a saída fica no Drive, o cache vai para ``runs/organism-cache`` na
    pasta do projeto para não consumir a cota do Drive; saídas locais mantêm o
    cache junto dos checkpoints. ``ORGANISM_CACHE_DIR`` sobrepõe o padrão.
    """
    env = os.environ.get("ORGANISM_CACHE_DIR")
    if env:
        return Path(env)
    out = Path(output_dir) if output_dir is not None else default_output_dir()
    root = drive_root()
    if root is not None:
        try:
            Path(out).resolve().relative_to(Path(root).resolve())
        except (OSError, ValueError):
            return Path(out)
        return Path(__file__).resolve().parents[2] / "runs" / "organism-cache"
    return Path(out)


def default_drive_data_dir(*parts: str, fallback: str | Path | None = None) -> Path | None:
    root = drive_root()
    if root is None:
        return Path(fallback) if fallback is not None else None
    path = root / "organism" / "data"
    for part in parts:
        path /= part
    return path


def default_books_dir(fallback: str | Path | None = None) -> Path | None:
    root = drive_root()
    if root is not None:
        return root / "578 Livros"
    return Path(fallback) if fallback is not None else None


def source_key(path: str | Path) -> str:
    """Chave estável para cursores/índice entre Windows local e Colab."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    root = drive_root()
    if root is not None:
        try:
            return "drive:" + candidate.relative_to(root).as_posix()
        except ValueError:
            pass
    try:
        return "repo:" + candidate.relative_to(Path.cwd()).as_posix()
    except ValueError:
        pass
    return candidate.as_posix()
