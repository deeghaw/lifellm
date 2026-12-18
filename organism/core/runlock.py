from __future__ import annotations

import os
from pathlib import Path


class TrainingRunLock:
    """Garante uma execução de treino por diretório de checkpoints."""

    def __init__(self, output_dir:Path|str):
        self.path=Path(output_dir)/".training.lock"
        self.handle=None

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.handle=self.path.open("a+b")
        if self.path.stat().st_size==0:
            self.handle.write(b"\0"); self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close(); self.handle=None
            raise RuntimeError(f"Já existe um treino ativo usando '{self.path.parent}'. Aguarde ou pare a outra execução.") from exc
        return self

    def __exit__(self,*_):
        if self.handle is None: return
        self.handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(self.handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(),fcntl.LOCK_UN)
        self.handle.close(); self.handle=None
