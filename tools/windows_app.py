from __future__ import annotations

import os
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organism.core.paths import default_books_dir, default_drive_data_dir, default_output_dir


def python_command() -> str:
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        console = executable.with_name("python.exe")
        if console.exists():
            return str(console)
    local = ROOT / ".venv" / "Scripts" / "python.exe"
    if local.exists():
        return str(local)
    return shutil.which("python") or str(executable)


class OrganismApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ORGANISM | Laboratório de treinamento")
        self.geometry("1120x820")
        self.minsize(900, 680)
        self.configure(bg="#10151d")
        self.python = python_command()
        self.events: queue.Queue = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.worker: threading.Thread | None = None
        self.chat_worker: threading.Thread | None = None
        self.chat_session = None
        self.chat_history: list[tuple[str, str]] = []
        self.active_can_stop = False
        self.pending_close = False
        self.stop_path = ROOT / "runs" / "windows_app.stop"
        self.data_paths: list[str] = [str(ROOT / "data" / "curriculum")]
        self.vars: dict[str, tk.StringVar] = {}
        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)

    def _style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#10151d")
        style.configure("Panel.TFrame", background="#19222e")
        style.configure("TLabel", background="#10151d", foreground="#e7edf5", font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background="#19222e", foreground="#e7edf5", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#10151d", foreground="#f4f7fb", font=("Segoe UI Semibold", 21))
        style.configure("Hint.TLabel", background="#10151d", foreground="#93a3b5", font=("Segoe UI", 9))
        style.configure("MetricName.TLabel", background="#19222e", foreground="#91a2b5", font=("Segoe UI", 9))
        style.configure("MetricValue.TLabel", background="#19222e", foreground="#76d7c4", font=("Segoe UI Semibold", 14))
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(12, 8), background="#26384a", foreground="#e7edf5")
        style.map("TButton", background=[("active", "#34516a"), ("disabled", "#202a35")])
        style.configure("Accent.TButton", background="#167d74", foreground="white")
        style.map("Accent.TButton", background=[("active", "#21998d")])
        style.configure("Stop.TButton", background="#7a3e46", foreground="white")
        style.map("Stop.TButton", background=[("active", "#a54d59")])
        style.configure("TNotebook", background="#10151d", borderwidth=0)
        style.configure("TNotebook.Tab", background="#19222e", foreground="#aab9c9", padding=(16, 9), font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab", background=[("selected", "#26384a")], foreground=[("selected", "#ffffff")])
        style.configure("TEntry", fieldbackground="#202b38", foreground="#f1f5f9", insertcolor="#ffffff", padding=6)
        style.configure("TSpinbox", fieldbackground="#202b38", foreground="#f1f5f9", arrowcolor="#d9e2ed", padding=5)
        style.configure("TCheckbutton", background="#19222e", foreground="#d9e2ed")
        style.configure("Horizontal.TProgressbar", background="#28b39e", troughcolor="#26313d", bordercolor="#26313d")

    def _build(self):
        header = ttk.Frame(self, padding=(24, 20, 24, 12))
        header.pack(fill="x")
        header_row = ttk.Frame(header)
        header_row.pack(fill="x")
        heading = ttk.Frame(header_row)
        heading.pack(side="left", fill="x", expand=True)
        ttk.Label(heading, text="ORGANISM", style="Title.TLabel").pack(anchor="w")
        ttk.Label(heading, text="Aquisição de conteúdo, crescimento e treinamento em um só lugar", style="Hint.TLabel").pack(anchor="w", pady=(3, 0))
        self.continuous_button = ttk.Button(header_row, text="Iniciar treinamento contínuo", style="Accent.TButton", command=lambda: self.start_training(continuous=True))
        self.continuous_button.pack(side="right", padx=(16, 0), pady=(4, 0))

        cards = ttk.Frame(self, padding=(24, 8, 24, 14))
        cards.pack(fill="x")
        self.metric_labels = {}
        for key, title, value in (("stage", "ETAPA", "Parado"), ("generation", "GERAÇÃO", "—"), ("loss", "AVALIAÇÃO", "—"), ("meaning_top1", "SIGNIFICADO · QA TOP1", "—"), ("corpus", "ACERVO", "—")):
            card = ttk.Frame(cards, style="Panel.TFrame", padding=(14, 10))
            card.pack(side="left", fill="x", expand=True, padx=(0, 9))
            ttk.Label(card, text=title, style="MetricName.TLabel").pack(anchor="w")
            label = ttk.Label(card, text=value, style="MetricValue.TLabel")
            label.pack(anchor="w", pady=(3, 0))
            self.metric_labels[key] = label

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        self.run_tab = ttk.Frame(self.tabs, padding=16)
        self.source_tab = ttk.Frame(self.tabs, padding=16)
        self.sequence_tab = ttk.Frame(self.tabs, padding=16)
        self.log_tab = ttk.Frame(self.tabs, padding=12)
        self.chat_tab = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(self.run_tab, text="Treinamento")
        self.tabs.add(self.source_tab, text="Fontes de conteúdo")
        self.tabs.add(self.sequence_tab, text='Sequ\xeancia curricular')
        self.tabs.add(self.log_tab, text="Execução ao vivo")
        self.tabs.add(self.chat_tab, text="Chat")
        self._build_run_tab()
        self._build_source_tab()
        self._build_sequence_tab()
        self._build_log_tab()
        self._build_chat_tab()

        footer = ttk.Frame(self, padding=(24, 0, 24, 18))
        footer.pack(fill="x")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=180)
        self.progress.pack(side="left", fill="x", expand=True, padx=(0, 14))
        self.run_button = ttk.Button(footer, text="Executar ciclos definidos", command=self.start_training)
        self.run_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(footer, text="Parar após o ciclo", style="Stop.TButton", command=self.request_stop, state="disabled")
        self.stop_button.pack(side="left")

    def _var(self, name: str, default: str) -> tk.StringVar:
        value = tk.StringVar(value=default)
        self.vars[name] = value
        return value

    def _field(self, parent, label: str, name: str, default: str, row: int, column: int = 0, width: int = 20):
        ttk.Label(parent, text=label, style="Panel.TLabel").grid(row=row, column=column, sticky="w", padx=(0, 8), pady=5)
        entry = ttk.Entry(parent, textvariable=self._var(name, default), width=width)
        entry.grid(row=row, column=column + 1, sticky="ew", padx=(0, 16), pady=5)
        return entry

    def _section(self, parent, title: str, row: int):
        ttk.Label(parent, text=title, style="Panel.TLabel", font=("Segoe UI Semibold", 11)).grid(row=row, column=0, columnspan=4, sticky="w", pady=(9, 4))

    def _build_run_tab(self):
        top = ttk.Frame(self.run_tab, style="Panel.TFrame", padding=14)
        top.pack(fill="x", pady=(0, 12))
        top.columnconfigure(1, weight=1)
        self._section(top, "Pastas de treinamento", 0)
        ttk.Label(top, text="O app reúne os arquivos de todas as pastas selecionadas.", style="Panel.TLabel").grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 4))
        self.data_list = tk.Listbox(top, height=3, bg="#202b38", fg="#edf2f7", selectbackground="#167d74", relief="flat", highlightthickness=0, font=("Segoe UI", 9))
        self.data_list.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(2, 7))
        self._refresh_data_list()
        actions = ttk.Frame(top, style="Panel.TFrame")
        actions.grid(row=2, column=3, sticky="ns", padx=(8, 0))
        ttk.Button(actions, text="Adicionar pasta", command=self.add_data_folder).pack(fill="x", pady=(0, 5))
        ttk.Button(actions, text="Remover selecionada", command=self.remove_data_folder).pack(fill="x")

        params = ttk.Frame(self.run_tab, style="Panel.TFrame", padding=14)
        params.pack(fill="x", pady=(0, 12))
        params.columnconfigure(1, weight=1)
        params.columnconfigure(3, weight=1)
        self._section(params, "Parâmetros", 0)
        self._field(params, "Número de ciclos finitos", "cycles", "10", 1, 0)
        self._field(params, "Passos por etapa", "steps", "100", 1, 2)
        self._field(params, "Passos de maturação", "mature", "40", 2, 0)
        self._field(params, "Crescer a cada ciclos (0 = desligado)", "grow", "4", 2, 2)
        self._field(params, "Máximo de camadas", "max_layers", "64", 3, 0)
        ttk.Label(params, text="O crescimento validado adiciona camadas MoE e testa regressões.", style="Panel.TLabel").grid(row=3, column=2, sticky="w", padx=8)
        self._field(params, "Novas palavras por ciclo", "new_vocab", "256", 4, 0)
        self._field(params, "Novos subtermos por ciclo", "new_ngrams", "64", 4, 2)
        self._field(params, "Pasta de checkpoints", "out", str(default_output_dir(ROOT / "runs" / "organism")), 5, 0, width=46)
        ttk.Button(params, text="Procurar", command=lambda: self._browse_directory("out", "Escolha a pasta de checkpoints")).grid(row=5, column=3, sticky="w")

        actions = ttk.Frame(self.run_tab, style="Panel.TFrame", padding=14)
        actions.pack(fill="both", expand=True)
        self._section(actions, "Ações auxiliares", 0)
        ttk.Label(actions, text="Preparar currículo ou baixar a Wikipédia sem sair do app.", style="Panel.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 7))
        ttk.Button(actions, text="Gerar currículo", command=self.generate_curriculum).grid(row=2, column=0, sticky="w", padx=(0, 8))
        ttk.Button(actions, text="Baixar dump da Wikipédia", command=self.fetch_wikipedia_dump).grid(row=2, column=1, sticky="w")
        ttk.Label(actions, text=f"Python: {self.python}", style="Panel.TLabel").grid(row=3, column=0, columnspan=3, sticky="w", pady=(12, 0))

    def _build_sequence_tab(self):
        panel = ttk.Frame(self.sequence_tab, style="Panel.TFrame", padding=16)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="Etapas aplicadas no treinamento", style="Panel.TLabel", font=("Segoe UI Semibold", 11)).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, text='Selecione uma etapa e use os bot\xf5es para mudar a ordem. Etapas sem documentos s\xe3o ignoradas.', style="Panel.TLabel", wraplength=760).grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 12))
        self.curriculum_labels = {
            "foundation": 'Linguagem e fundamentos',
            "semantics": 'Sem\xe2ntica e compreens\xe3o',
            "reasoning": 'Racioc\xednio, matem\xe1tica e ci\xeancias',
            "knowledge": 'Conhecimento geral',
            "programacao": 'Programa\xe7\xe3o',
            "infra_redes": 'Infraestrutura de redes',
            "livros": 'Livros EPUB',
            "dialogue": 'Di\xe1logo',
        }
        self.curriculum_order = list(self.curriculum_labels)
        self.curriculum_list = tk.Listbox(panel, height=8, bg="#202b38", fg="#edf2f7", selectbackground="#167d74", relief="flat", highlightthickness=0, font=("Segoe UI", 10), exportselection=False)
        self.curriculum_list.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        controls = ttk.Frame(panel, style="Panel.TFrame")
        controls.grid(row=2, column=1, sticky="n")
        ttk.Button(controls, text="Mover para cima", command=lambda: self._move_curriculum_stage(-1)).pack(fill="x", pady=(0, 6))
        ttk.Button(controls, text="Mover para baixo", command=lambda: self._move_curriculum_stage(1)).pack(fill="x", pady=(0, 16))
        ttk.Button(controls, text="Restaurar ordem padr\u00e3o", command=self._reset_curriculum_order).pack(fill="x")
        panel.rowconfigure(2, weight=1)
        self._refresh_curriculum_list()

    def _refresh_curriculum_list(self, selected=0):
        self.curriculum_list.delete(0, tk.END)
        for name in self.curriculum_order:
            self.curriculum_list.insert(tk.END, self.curriculum_labels[name])
        if self.curriculum_order:
            selected = max(0, min(selected, len(self.curriculum_order) - 1))
            self.curriculum_list.selection_set(selected)
            self.curriculum_list.activate(selected)

    def _move_curriculum_stage(self, direction: int):
        selected = self.curriculum_list.curselection()
        if not selected:
            return
        index = selected[0]
        destination = index + direction
        if destination < 0 or destination >= len(self.curriculum_order):
            return
        self.curriculum_order[index], self.curriculum_order[destination] = self.curriculum_order[destination], self.curriculum_order[index]
        self._refresh_curriculum_list(destination)

    def _reset_curriculum_order(self):
        self.curriculum_order = list(self.curriculum_labels)
        self._refresh_curriculum_list()

    def _build_source_tab(self):
        panel = ttk.Frame(self.source_tab, style="Panel.TFrame", padding=16)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        panel.columnconfigure(3, weight=1)
        self._section(panel, "Livros EPUB", 0)
        drive_books = default_books_dir()
        local_books = ROOT / "data" / "578 Livros"
        default_books = drive_books if drive_books is not None and drive_books.is_dir() else (local_books if local_books.is_dir() else None)
        books_dir = str(default_books) if default_books else ""
        self._field(panel, "Pasta dos livros", "epub_dir", books_dir, 1, 0, width=34)
        ttk.Button(panel, text="Procurar", command=lambda: self._browse_directory("epub_dir", "Escolha a pasta com arquivos EPUB")).grid(row=1, column=3, sticky="w")
        self._field(panel, "Capítulos por ciclo", "epub_per", "6", 2, 0)
        self._field(panel, "Capítulos extras por geração", "epub_growth", "0", 2, 2)

        self._section(panel, "Wikipédia por temas", 3)
        self._field(panel, "Temas (opcional; separe por v\u00edrgula)", "wiki_topics", "", 4, 0, width=54)
        self._field(panel, "Artigos por ciclo", "wiki_topic_per", "4", 5, 0)
        self._field(panel, "Dump local (.bz2 ou .xml)", "wiki_dump", "", 6, 0, width=34)
        ttk.Button(panel, text="Procurar", command=lambda: self._browse_file("wiki_dump", "Escolha o dump da Wikipédia")).grid(row=6, column=3, sticky="w")
        self._field(panel, "Artigos do dump por ciclo", "wiki_per", "20", 7, 0)
        self._field(panel, "Artigos extras por geração", "wiki_growth", "0", 7, 2)

        self._section(panel, "Documentação técnica em português", 8)
        self._field(panel, "Páginas oficiais por ciclo", "technical_per", "4", 9, 0)
        self.technical_enabled = tk.BooleanVar(value=True)
        ttk.Checkbutton(panel, text="Adquirir documentação de Python, MDN, NIC.br e CERT.br", variable=self.technical_enabled).grid(row=9, column=2, columnspan=3, sticky="w")

        self._section(panel, "Hugging Face Datasets", 10)
        self._field(panel, "Dataset(s) separados por vírgula", "hf_dataset", "wikimedia/wikipedia", 11, 0, width=34)
        self._field(panel, "Configuração", "hf_config", "20231101.pt", 11, 2)
        self._field(panel, "Campo de título (opcional)", "hf_title", "title", 12, 0)
        self._field(panel, "Textos por ciclo", "hf_per", "20", 12, 2)
        self._field(panel, "Textos extras por geração", "hf_growth", "2", 13, 0)
        self._field(panel, "Pasta de cache/corpus", "hf_dir", str(default_drive_data_dir("wikipedia", fallback=ROOT / "data" / "wikipedia")), 13, 2, width=34)
        ttk.Button(panel, text="Procurar", command=lambda: self._browse_directory("hf_dir", "Escolha a pasta do dataset")).grid(row=13, column=4, sticky="w")
        token_entry = self._field(panel, "Token Hugging Face (opcional)", "hf_token", os.environ.get("HF_TOKEN", ""), 14, 0, width=34)
        token_entry.configure(show="•")

        ttk.Label(panel, text="Fontes oficiais avançam por cursor e respeitam a taxa de acesso. O texto adquirido fica associado ao domínio de programação ou infraestrutura de redes; os links e metadados da fonte acompanham cada página. O token aumenta os limites de download do Hugging Face; se vazio e HF_TOKEN estiver no ambiente, o valor do ambiente é usado.", style="Panel.TLabel", wraplength=900).grid(row=15, column=0, columnspan=5, sticky="w", pady=(18, 0))

    def _build_log_tab(self):
        self.log = tk.Text(self.log_tab, bg="#0b1016", fg="#d5e1ed", insertbackground="white", relief="flat", wrap="word", font=("Cascadia Mono", 9), padx=12, pady=10)
        scrollbar = ttk.Scrollbar(self.log_tab, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.log.tag_configure("error", foreground="#ff8585")
        self.log.tag_configure("metric", foreground="#76d7c4")
        self._append_log("Pronto. Configure as fontes e inicie um ciclo de treinamento.\n")

    def _build_chat_tab(self):
        panel = ttk.Frame(self.chat_tab, style="Panel.TFrame", padding=14)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(panel, style="Panel.TFrame")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.chat_status = tk.StringVar(value="O chat gera a resposta diretamente com o modelo do checkpoint, sem filtro nem respostas prontas.")
        ttk.Label(toolbar, textvariable=self.chat_status, style="Panel.TLabel").pack(side="left", fill="x", expand=True)
        self.chat_refresh_button = ttk.Button(toolbar, text="Atualizar modelo", command=self.refresh_chat_model)
        self.chat_refresh_button.pack(side="right")

        history_frame = ttk.Frame(panel, style="Panel.TFrame")
        history_frame.grid(row=1, column=0, sticky="nsew")
        history_frame.columnconfigure(0, weight=1)
        history_frame.rowconfigure(0, weight=1)
        self.chat_view = tk.Text(history_frame, bg="#0b1016", fg="#d5e1ed", insertbackground="white", relief="flat", wrap="word", font=("Segoe UI", 10), padx=14, pady=12, state="disabled")
        scrollbar = ttk.Scrollbar(history_frame, orient="vertical", command=self.chat_view.yview)
        self.chat_view.configure(yscrollcommand=scrollbar.set)
        self.chat_view.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.chat_view.tag_configure("user", foreground="#8ee0d0", font=("Segoe UI Semibold", 10))
        self.chat_view.tag_configure("assistant", foreground="#d5e1ed", font=("Segoe UI", 10))
        self.chat_view.tag_configure("error", foreground="#ff8585", font=("Segoe UI", 10))

        compose = ttk.Frame(panel, style="Panel.TFrame")
        compose.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        compose.columnconfigure(0, weight=1)
        self.chat_input = ttk.Entry(compose)
        self.chat_input.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.chat_input.bind("<Return>", self._chat_enter)
        self.chat_send_button = ttk.Button(compose, text="Enviar", style="Accent.TButton", command=self.send_chat)
        self.chat_send_button.grid(row=0, column=1)

    def _chat_enter(self, _event):
        self.send_chat()
        return "break"

    @staticmethod
    def _chat_checkpoint(out_dir: Path) -> tuple[str, int]:
        current_path = out_dir / "current.json"
        if not current_path.exists():
            raise RuntimeError("Ainda não há um checkpoint treinado. Aguarde a primeira geração.")
        last_error = None
        for _ in range(20):
            try:
                checkpoint_id = json.loads(current_path.read_text(encoding="utf-8"))["current"]
                genome_path = out_dir / "checkpoints" / checkpoint_id / "genome.json"
                genome = json.loads(genome_path.read_text(encoding="utf-8"))
                return checkpoint_id, int(genome["generation"])
            except (OSError, KeyError, TypeError, ValueError) as exc:
                last_error = exc
                time.sleep(0.25)
        raise RuntimeError("O checkpoint atual não ficou disponível após várias tentativas. Tente atualizar o modelo novamente.") from last_error

    def _output_directory(self) -> Path:
        path = Path(self.vars["out"].get().strip() or "runs/organism")
        return path if path.is_absolute() else ROOT / path

    def refresh_chat_model(self):
        if self.chat_worker and self.chat_worker.is_alive():
            return
        out_dir = self._output_directory()
        self.chat_status.set("Carregando o último checkpoint salvo...")
        self.chat_refresh_button.configure(state="disabled")
        self.chat_send_button.configure(state="disabled")
        self.chat_worker = threading.Thread(target=self._load_chat_worker, args=(out_dir,), daemon=True)
        self.chat_worker.start()

    def _load_chat_worker(self, out_dir: Path):
        try:
            from organism.cognition.dialogue import ChatSession
            checkpoint_id, _ = self._chat_checkpoint(out_dir)
            session = ChatSession.load_latest(checkpoint_id, out_dir)
            self.events.put(("chat_loaded", session))
        except Exception as exc:
            self.events.put(("chat_error", str(exc)))

    def send_chat(self):
        if self.chat_worker and self.chat_worker.is_alive():
            return
        message = self.chat_input.get().strip()
        if not message:
            return
        self.chat_input.delete(0, tk.END)
        self.chat_history.append(("user", message))
        self._append_chat("Você", message, "user")
        self.chat_status.set("Gerando resposta...")
        self.chat_send_button.configure(state="disabled")
        self.chat_refresh_button.configure(state="disabled")
        out_dir = self._output_directory()
        history = list(self.chat_history)
        session = self.chat_session
        self.chat_worker = threading.Thread(target=self._reply_chat_worker, args=(out_dir, history, session), daemon=True)
        self.chat_worker.start()

    def _reply_chat_worker(self, out_dir: Path, history: list[tuple[str, str]], session):
        try:
            from organism.cognition.dialogue import ChatSession
            checkpoint_id, generation = self._chat_checkpoint(out_dir)
            if session is None or session.root != out_dir.resolve() or session.checkpoint_id != checkpoint_id or session.generation != generation:
                session = ChatSession.load_latest(checkpoint_id, out_dir)
            answer = session.reply(history)
            self.events.put(("chat_reply", (session, answer)))
        except Exception as exc:
            self.events.put(("chat_error", str(exc)))

    def _append_chat(self, speaker: str, message: str, tag: str):
        self.chat_view.configure(state="normal")
        self.chat_view.insert(tk.END, f"{speaker}\n", tag)
        if tag == "error":
            self.chat_view.insert(tk.END, f"{message.strip()}\n\n", tag)
        else:
            self.chat_view.insert(tk.END, f"{message.strip()}\n\n")
        self.chat_view.configure(state="disabled")
        self.chat_view.see(tk.END)

    def _refresh_data_list(self):
        self.data_list.delete(0, tk.END)
        for path in self.data_paths:
            self.data_list.insert(tk.END, path)

    def add_data_folder(self):
        path = filedialog.askdirectory(title="Adicionar pasta de corpus", initialdir=str(ROOT / "data"))
        if path and path not in self.data_paths:
            self.data_paths.append(path)
            self._refresh_data_list()

    def remove_data_folder(self):
        selection = self.data_list.curselection()
        if selection:
            del self.data_paths[selection[0]]
            self._refresh_data_list()

    def _browse_directory(self, name: str, title: str):
        initial = self.vars[name].get() or str(ROOT / "data")
        path = filedialog.askdirectory(title=title, initialdir=initial if Path(initial).is_dir() else str(ROOT))
        if path:
            self.vars[name].set(path)

    def _browse_file(self, name: str, title: str):
        path = filedialog.askopenfilename(title=title, filetypes=[("Dump XML/BZip2", "*.bz2 *.xml"), ("Todos os arquivos", "*.*")])
        if path:
            self.vars[name].set(path)

    def _number(self, name: str, label: str, minimum: int = 0) -> int:
        try:
            value = int(self.vars[name].get())
        except ValueError as exc:
            raise ValueError(f"{label}: informe um número inteiro.") from exc
        if value < minimum:
            raise ValueError(f"{label}: o valor mínimo é {minimum}.")
        return value

    def _build_command(self, continuous: bool = False) -> list[str]:
        if not self.data_paths:
            raise ValueError("Adicione pelo menos uma pasta de corpus.")
        cycles = None if continuous else self._number("cycles", "Número de ciclos finitos", 1)
        cmd = [self.python, "-u", "main.py", "develop", "--data", *self.data_paths,
               "--out", self.vars["out"].get().strip() or "runs/organism",
               "--steps", str(self._number("steps", "Passos por etapa", 1)),
               "--mature-steps", str(self._number("mature", "Passos de maturação")),
               "--grow-every", str(self._number("grow", "Crescimento")),
               "--max-layers", str(self._number("max_layers", "Máximo de camadas", 1)),
               "--max-new-vocab", str(self._number("new_vocab", "Novas palavras")),
               "--max-new-ngrams", str(self._number("new_ngrams", "Novos subtermos"))]
        if cycles is not None:
            cmd.extend(["--cycles", str(cycles)])
        try:
            self.stop_path.unlink(missing_ok=True)
        except OSError as exc:
            raise ValueError(f"Nao foi possivel limpar o pedido de parada anterior: {exc}") from exc
        cmd.extend(["--stop-file", str(self.stop_path), "--content-order", *self.curriculum_order])
        epub_dir = self.vars["epub_dir"].get().strip()
        if epub_dir:
            if not Path(epub_dir).is_dir(): raise ValueError(f"Pasta EPUB não encontrada: {epub_dir}")
            cmd.extend(["--epub-dir", epub_dir, "--epub-per-cycle", str(self._number("epub_per", "Capítulos por ciclo", 1)), "--epub-growth", str(self._number("epub_growth", "Capítulos extras"))])
        wiki_dump = self.vars["wiki_dump"].get().strip()
        if wiki_dump:
            if not Path(wiki_dump).is_file(): raise ValueError(f"Dump não encontrado: {wiki_dump}")
            cmd.extend(["--wiki-dump", wiki_dump, "--wiki-per-cycle", str(self._number("wiki_per", "Artigos do dump", 1)), "--wiki-growth", str(self._number("wiki_growth", "Artigos extras"))])
        topics = [topic.strip() for topic in self.vars["wiki_topics"].get().split(",") if topic.strip()]
        if topics:
            cmd.extend(["--wiki-topics", *topics, "--wiki-topic-per-cycle", str(self._number("wiki_topic_per", "Artigos por tema", 1))])
        if self.technical_enabled.get():
            cmd.extend(["--technical-per-cycle", str(self._number("technical_per", "Páginas técnicas por ciclo", 1))])
        else:
            cmd.append("--no-technical-sources")
        hf_datasets = [repo.strip() for repo in self.vars["hf_dataset"].get().split(",") if repo.strip()]
        if hf_datasets:
            cmd.extend(["--hf-dataset", *hf_datasets, "--hf-per-cycle", str(self._number("hf_per", "Textos por ciclo", 1)), "--hf-growth", str(self._number("hf_growth", "Textos extras")), "--hf-dir", self.vars["hf_dir"].get().strip() or "data/aurora"])
            if self.vars["hf_config"].get().strip(): cmd.extend(["--hf-config", self.vars["hf_config"].get().strip()])
            if self.vars["hf_title"].get().strip(): cmd.extend(["--hf-title-field", self.vars["hf_title"].get().strip()])
        return cmd

    def start_training(self, continuous: bool = False):
        try:
            command = self._build_command(continuous=continuous)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Parâmetros inválidos", str(exc), parent=self)
            return
        label = "Treinamento contínuo iniciado" if continuous else "Ciclos finitos iniciados"
        self._launch([command], label, can_stop=True)

    def generate_curriculum(self):
        commands = [[self.python, "-u", "tools/generate_reasoning.py"], [self.python, "-u", "tools/generate_curriculum.py"], [self.python, "-u", "tools/generate_dialogue.py"]]
        self._launch(commands, "Geração do currículo iniciada")

    def fetch_wikipedia_dump(self):
        self.vars["wiki_dump"].set(str(ROOT / "data" / "dumps" / "ptwiki-latest-pages-articles-multistream.xml.bz2"))
        self._launch([[self.python, "-u", "main.py", "fetch-dump", "--out", "data/dumps"]], "Download do dump iniciado")

    def _launch(self, commands: list[list[str]], label: str, can_stop: bool = False):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Execução em andamento", "Aguarde o processo atual terminar.", parent=self)
            return
        self.metric_labels["stage"].configure(text=label)
        self.active_can_stop = can_stop
        self.run_button.configure(state="disabled")
        self.continuous_button.configure(state="disabled")
        self.stop_button.configure(state="normal" if can_stop else "disabled")
        self.progress.start(12)
        self.tabs.select(self.log_tab)
        self.worker = threading.Thread(target=self._run_commands, args=(commands,), daemon=True)
        self.worker.start()

    def _run_commands(self, commands: list[list[str]]):
        result = 0
        log_path = ROOT / "runs" / "windows_app.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def persist(text: str):
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()

        for command in commands:
            command_line = f"\n$ {' '.join(command)}\n"
            self.events.put(("log", command_line))
            persist(command_line)
            try:
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                hf_token = self.vars.get("hf_token") and self.vars["hf_token"].get().strip()
                if hf_token:
                    env["HF_TOKEN"] = hf_token
                self.process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    self.events.put(("log", line))
                    persist(line)
                    self._parse_progress(line)
                result = self.process.wait()
                self.process = None
                if result != 0:
                    break
            except Exception as exc:
                result = 1
                error_line = f"[erro] {exc}\n"
                self.events.put(("log", error_line))
                persist(error_line)
                break
        self.events.put(("done", result))

    def _parse_progress(self, line: str):
        if line.startswith("[meaning:dialogue]"):
            match = re.search(r"top1=([\d.]+)", line)
            if match: self.events.put(("metric", ("meaning_top1", f"{float(match.group(1)):.0%}")))
        match = re.search(r"\[train\] gen=(\d+) eval_loss=([\d.]+)", line)
        if match:
            self.events.put(("metric", ("generation", match.group(1))))
            self.events.put(("metric", ("loss", match.group(2))))
            self.events.put(("metric", ("stage", "Treinando")))
        match = re.search(r"\[cycle\] (\d+) docs \((\d+) holdout\)", line)
        if match:
            self.events.put(("metric", ("corpus", f"{match.group(1)} docs · {match.group(2)} holdout")))
        if line.startswith("[feed]"):
            self.events.put(("metric", ("stage", "Adquirindo conteúdo")))
        elif line.startswith("[download]"):
            self.events.put(("metric", ("stage", "Baixando dump")))
        elif line.startswith("[forager:"):
            self.events.put(("metric", ("stage", "Adquirindo conteúdo")))
        elif line.startswith("[eval]"):
            match = re.search(r"loss=([\d.]+)", line)
            if match: self.events.put(("metric", ("loss", match.group(1))))
            self.events.put(("metric", ("stage", "Avaliando")))
        elif line.startswith("[genesis]"):
            self.events.put(("metric", ("stage", "Preparando corpus inicial")))
        elif line.startswith("[mature]"):
            self.events.put(("metric", ("stage", "Maturação")))
        elif line.startswith("[grow]"):
            self.events.put(("metric", ("stage", "Crescimento do modelo")))

    def request_stop(self):
        try:
            self.stop_path.parent.mkdir(parents=True, exist_ok=True)
            self.stop_path.write_text("stop after cycle", encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Falha ao pedir parada", str(exc), parent=self)
            return
        self.stop_button.configure(state="disabled")
        self.metric_labels["stage"].configure(text='Parando ap\xf3s o ciclo')
        self._append_log('\nPedido de parada recebido. O ciclo atual ser\xe1 salvo antes de encerrar.\n')

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log": self._append_log(value)
                elif kind == "metric": self.metric_labels[value[0]].configure(text=value[1])
                elif kind == "chat_loaded":
                    self.chat_session = value
                    self.chat_status.set(f"Modelo puro · geração {value.generation} · resposta direta sem filtro")
                    self.chat_send_button.configure(state="normal")
                    self.chat_refresh_button.configure(state="normal")
                elif kind == "chat_reply":
                    self.chat_session, answer = value
                    self.chat_history.append(("assistant", answer))
                    self._append_chat("ORGANISM", answer or "(sem resposta)", "assistant")
                    self.chat_status.set(f"Modelo puro · geração {self.chat_session.generation} · resposta direta sem filtro")
                    self.chat_send_button.configure(state="normal")
                    self.chat_refresh_button.configure(state="normal")
                    self.chat_input.focus_set()
                elif kind == "chat_error":
                    self.chat_status.set(value)
                    self._append_chat("Chat", value, "error")
                    self.chat_send_button.configure(state="normal")
                    self.chat_refresh_button.configure(state="normal")
                elif kind == "done":
                    self.process = None
                    self.progress.stop()
                    self.run_button.configure(state="normal")
                    self.continuous_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    try:
                        self.stop_path.unlink(missing_ok=True)
                    except OSError as exc:
                        self._append_log(f"\n[erro] Nao foi possivel limpar o pedido de parada: {exc}\n")
                    self.active_can_stop = False
                    status = "Concluído" if value == 0 else f"Finalizado com código {value}"
                    self.metric_labels["stage"].configure(text=status)
                    self._append_log(f"\n{status}.\n")
                    if self.pending_close:
                        self.destroy()
                        return
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _on_close(self):
        if self.worker and self.worker.is_alive():
            if self.active_can_stop:
                close = messagebox.askyesno("Treinamento em andamento", "Pedir parada segura após o ciclo atual e fechar o aplicativo?", parent=self)
                if close:
                    self.pending_close = True
                    self.request_stop()
            else:
                close = messagebox.askyesno("Tarefa em andamento", "Fechar o aplicativo quando a tarefa atual terminar?", parent=self)
                if close: self.pending_close = True
            return
        self.destroy()

    def _append_log(self, text: str):
        tag = "error" if "erro" in text.lower() or "traceback" in text.lower() else ("metric" if text.startswith(("[eval]", "[train]", "[mature]", "[grow]", "[feed]", "[meaning:")) else None)
        if tag: self.log.insert(tk.END, text, tag)
        else: self.log.insert(tk.END, text)
        self.log.see(tk.END)


if __name__ == "__main__":
    app=OrganismApp()
    if "--start-continuous" in sys.argv[1:]: app.after(700,lambda:app.start_training(continuous=True))
    app.mainloop()
