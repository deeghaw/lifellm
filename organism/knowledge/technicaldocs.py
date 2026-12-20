from __future__ import annotations

import hashlib
import json
import email.utils
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path


SOURCES = {
    "linguagem": [
        ("Dicionário Priberam - palavra", "https://dicionario.priberam.org/palavra"),
        ("Dicionário Priberam - linguagem", "https://dicionario.priberam.org/linguagem"),
        ("Dicionário Priberam - contexto", "https://dicionario.priberam.org/contexto"),
        ("Dicionário Priberam - aprendizagem", "https://dicionario.priberam.org/aprendizagem"),
        ("Michaelis - palavra", "https://michaelis.uol.com.br/moderno-portugues/busca/portugues-brasileiro/palavra/"),
        ("Michaelis - linguagem", "https://michaelis.uol.com.br/moderno-portugues/busca/portugues-brasileiro/linguagem/"),
        ("Michaelis - contexto", "https://michaelis.uol.com.br/moderno-portugues/busca/portugues-brasileiro/contexto/"),
        ("Dicio - palavra", "https://www.dicio.com.br/palavra/"),
        ("Dicio - linguagem", "https://www.dicio.com.br/linguagem/"),
        ("Dicio - contexto", "https://www.dicio.com.br/contexto/"),
    ],
    "programacao": [
        ("Tutorial oficial do Python", "https://docs.python.org/pt-br/3/tutorial/"),
        ("Biblioteca socket do Python", "https://docs.python.org/pt-br/3/library/socket.html"),
        ("Biblioteca ipaddress do Python", "https://docs.python.org/pt-br/3/library/ipaddress.html"),
        ("Biblioteca asyncio do Python", "https://docs.python.org/pt-br/3/library/asyncio.html"),
        ("Biblioteca unittest do Python", "https://docs.python.org/pt-br/3/library/unittest.html"),
        ("Biblioteca logging do Python", "https://docs.python.org/pt-br/3/library/logging.html"),
    ],
    "infra_redes": [
        ("Visão geral do HTTP - MDN", "https://developer.mozilla.org/pt-BR/docs/Web/HTTP/Guides/Overview"),
        ("Métodos HTTP - MDN", "https://developer.mozilla.org/pt-BR/docs/Web/HTTP/Reference/Methods"),
        ("Códigos de status HTTP - MDN", "https://developer.mozilla.org/pt-BR/docs/Web/HTTP/Reference/Status"),
        ("Endereçamento IPv6 - NIC.br", "https://ipv6.br/post/enderecamento-ipv6/"),
        ("Ative e use IPv6 - NIC.br", "https://www.ipv6.br/post/ative-e-use-o-ipv6/"),
        ("Boas práticas para proteger redes - CERT.br", "https://cartilha.cert.br/dicas-rapidas/"),
        ("Segurança de redes domésticas - CERT.br", "https://cartilha.cert.br/fasciculos/"),
        ("TLS - Glossario MDN", "https://developer.mozilla.org/pt-BR/docs/Glossary/TLS"),
    ],
}

USER_AGENT = "ORGANISM-Research/0.3 (https://github.com/deeghaw/lifellm)"
MIN_REQUEST_INTERVAL = 1.1
MAX_PAGE_CHARS = 30000
_last_request = 0.0


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    BLOCK = {"address", "article", "blockquote", "br", "dd", "div", "dl", "dt", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre", "section", "table", "td", "th", "tr", "ul"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if self.skip_depth:
            if tag not in self.VOID:
                self.skip_depth += 1
            return
        if tag in self.SKIP:
            self.skip_depth = 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip_depth:
            if tag not in self.VOID:
                self.skip_depth -= 1
            return
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth and data.strip():
            self.parts.append(data)

    def text(self) -> str:
        paragraphs = []
        for line in "".join(self.parts).splitlines():
            normalized = " ".join(line.split())
            if normalized and (not paragraphs or paragraphs[-1] != normalized):
                paragraphs.append(normalized)
        return "\n\n".join(paragraphs)


def _download(url: str) -> tuple[str, str]:
    global _last_request
    delay = MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request)
    if delay > 0:
        time.sleep(delay)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "pt-BR,pt;q=0.9",
        },
    )
    _last_request = time.monotonic()
    with urllib.request.urlopen(request, timeout=25) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        raw = response.read(2_000_000).decode(charset, errors="replace")
        final_url = response.geturl()
    parser = _TextExtractor()
    parser.feed(raw)
    return final_url, parser.text()[:MAX_PAGE_CHARS]


class TechnicalDocsFeeder:
    """Downloads a small rotating set of official Portuguese technical docs."""

    def __init__(self, curriculum_dir: Path | str = "data/curriculum", work_dir: Path | str = "runs/organism/technical_work"):
        self.curriculum_dir = Path(curriculum_dir)
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "sources.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {
            "indices": {domain: 0 for domain in SOURCES},
            "retry_at": {},
            "file_index": 0,
        }
        self.state.setdefault("retry_at", {})

    def feed(self, n_items: int = 4) -> list[Path]:
        created: list[Path] = []
        if n_items <= 0:
            return created
        domains = tuple(SOURCES)
        for item_index in range(n_items):
            domain = domains[item_index % len(domains)]
            retry_at = float(self.state["retry_at"].get(domain, 0))
            if retry_at > time.time():
                print(f"[forager:docs:{domain}] aguardando {retry_at - time.time():.0f}s antes de nova tentativa", flush=True)
                continue
            index = int(self.state["indices"].get(domain, 0)) % len(SOURCES[domain])
            title, url = SOURCES[domain][index]
            try:
                final_url, body = _download(url)
            except urllib.error.HTTPError as exc:
                wait = exc.headers.get("Retry-After", "") if exc.headers else ""
                print(f"[forager:docs] HTTP {exc.code} em {url}; cursor mantido (Retry-After={wait or 'ausente'})", flush=True)
                if exc.code not in {408, 425, 429, 500, 502, 503, 504}:
                    self.state["indices"][domain] = (index + 1) % len(SOURCES[domain])
                else:
                    delay = self._retry_delay(wait, 5.0)
                    self.state["retry_at"][domain] = time.time() + delay
                self._save()
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"[forager:docs] falha temporária em {url}: {exc}; cursor mantido", flush=True)
                self.state["retry_at"][domain] = time.time() + 5.0
                self._save()
                break

            if len(body.strip()) < 200:
                print(f"[forager:docs] pagina sem texto suficiente: {url}; avancando", flush=True)
                self.state["indices"][domain] = (index + 1) % len(SOURCES[domain])
                self._save()
                continue

            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
            target_dir = self.curriculum_dir / domain / "fontes"
            target_dir.mkdir(parents=True, exist_ok=True)
            text_path = target_dir / f"doc-{digest}.txt"
            meta_path = text_path.with_suffix(".metadata.json")
            attributed = f"Fonte: {title}\nURL: {final_url}\n\n{body}"
            if not text_path.exists() or text_path.read_text(encoding="utf-8", errors="ignore") != attributed:
                text_path.write_text(attributed, encoding="utf-8")
                metadata = {
                    "title": title,
                    "url": final_url,
                    "requested_url": url,
                    "domain": domain,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                    "license_note": "Consulte e preserve os termos de uso e atribuição publicados pela fonte.",
                }
                meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            created.append(text_path)
            self.state["indices"][domain] = (index + 1) % len(SOURCES[domain])
            self.state["file_index"] = int(self.state.get("file_index", 0)) + 1
            self._save()
            print(f"[forager:docs:{domain}] {title}", flush=True)
        return created

    @staticmethod
    def _retry_delay(value: str, default: float) -> float:
        try:
            return max(5.0, float(value))
        except (TypeError, ValueError):
            try:
                when = email.utils.parsedate_to_datetime(value).timestamp()
                return max(5.0, when - time.time())
            except (TypeError, ValueError, OverflowError):
                return default

    def _save(self):
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
