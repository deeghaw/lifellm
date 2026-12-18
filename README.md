# ORGANISM

Plataforma experimental em Python/PyTorch para criar organismos neurais do zero, treinar checkpoints cumulativos, crescer arquiteturas e preservar linhagem.

## Passo a passo (Windows)

Abra o terminal **dentro da pasta do projeto** (`C:\genoma\lifellm`) e cole um comando por vez.

### 1. Preparar o ambiente (só na primeira vez)

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu130 --force-reinstall --no-deps
```

O segundo `pip` troca o torch CPU pelo CUDA (necessário para usar a GPU; pule se não tiver GPU).

### 2. Gerar o currículo (só na primeira vez ou após clone)

```powershell
python tools\generate_reasoning.py
python tools\generate_curriculum.py
```

### 3. Treinar (o comando principal)

```powershell
python main.py develop --data data\curriculum --epub-dir "data\578 Livros" --epub-per-cycle 5 --epub-growth 2 --steps 100
```

Isso faz tudo sozinho, em loop infinito:

- a cada ciclo, lê **5 capítulos novos** dos seus 578 livros (aumenta com a geração) e grava em `data\livros\`
- treina todos os domínios do currículo (linguagem, semântica, matemática, raciocínio, diálogo, literatura, conhecimento)
- faz maturação sobre replay e **cresce o modelo** a cada 3 ciclos
- salva o checkpoint a cada ciclo — pode fechar e retomar depois com o mesmo comando

Para treinar um número limitado de ciclos (ex.: 10):

```powershell
python main.py develop --data data\curriculum --epub-dir "data\578 Livros" --epub-per-cycle 5 --cycles 10 --steps 100
```

Para parar: `Ctrl+C`. Para retomar: rode o mesmo comando de novo — continua de onde parou.

### 4. Ver o progresso

```powershell
python main.py current
```

Mostra o ID do organismo atual. As métricas ficam em `runs\organism\checkpoints\<id>\genome.json` e relatórios em `runs\organism\report-*.json`.

### 5. Conversar com o organismo

```powershell
python main.py chat --checkpoint efa30d4a55bd --message "Olá, o que você aprendeu?"
```

(Troque o ID pelo resultado do passo 4.)

## Variações úteis

**Sem os livros** (só o currículo gerado):

```powershell
python main.py develop --data data\curriculum --steps 100
```

**Com corpus da Wikipédia** (baixa artigos aos poucos; a primeira vez demora mais):

```powershell
python main.py develop --data data\curriculum data\wikipedia --wiki-dump data\dumps\ptwiki-latest-pages-articles-multistream.xml.bz2 --wiki-per-cycle 20 --steps 100
```

Baixar o dump da Wikipédia (opcional, ~1 GB):

```powershell
python main.py fetch-dump
```

**Com dataset do Hugging Face** (ex.: Aurora-PT, ~265M textos):

```powershell
python main.py develop --data data\curriculum data\aurora --hf-dataset Itau-Unibanco/Aurora-PT --hf-per-cycle 20 --steps 100
```

**Parâmetros que você pode mexer:**

| Argumento | O que faz | Padrão |
|---|---|---|
| `--steps` | passos de treino por estágio, por ciclo | 100 |
| `--epub-per-cycle` | capítulos de livro por ciclo | 5 |
| `--epub-growth` | capítulos extras por geração | 0 |
| `--mature-steps` | passos de maturação (replay) | 50 |
| `--grow-every` | crescer o modelo a cada N ciclos (0 = nunca) | 3 |
| `--cycles` | número de ciclos (0 = infinito) | infinito |
| `--max-layers` / `--max-d-model` | teto de crescimento | 64 / 512 |
| `--out` | pasta de checkpoints e progresso | runs\organism |

## Interface gráfica (opcional)

```powershell
pip install streamlit
python -m streamlit run tools\dashboard.py
```

Abre em http://localhost:8501 — dá para ajustar parâmetros, disparar o treino e ver métricas/GPU/log ao vivo.

## Colab / Google Drive

Todo o progresso (`runs\`, `data\livros\`, feeds) fica **fora do git** — é local ou vai para o Drive. No Colab, monte o Drive e aponte os caminhos para lá:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
python main.py develop --data data/curriculum --out /content/drive/MyDrive/lifellm/runs --epub-dir "/content/drive/MyDrive/lifellm/data/578 Livros" --epub-per-cycle 5 --steps 100
```

Copie `data/578 Livros` e `data/curriculum` para o Drive mantendo a mesma estrutura de pastas.

## Como funciona por dentro

- `data/curriculum/<dominio>/` — corpus semente versionado; `*/gerado/` e `raciocinio/` são gerados por script (ignorados pelo git, regenere com os comandos do passo 2)
- `data/578 Livros/*.epub` — acervo local; o forrageador (`organism/knowledge/epubforager.py`) lê capítulo a capítulo com cursor persistente em `runs/organism/epub_work/feeder.json`
- `runs/organism/` — checkpoints, genomas, tokenizer, replay, cursores e relatórios (nunca commitado)
- GPU: detectada automaticamente (PyTorch CUDA); TF32 + BF16 + batch 16. `ORGANISM_FP16=1` volta para FP16; `ORGANISM_COMPILE=1` tenta `torch.compile`

## Testes

```powershell
pytest -q
```

## Limitações

A primeira versão é propositalmente compacta. A expansão de largura ainda não possui conversão segura de pesos para dimensões incompatíveis; a expansão de camadas é a estratégia reproduzível principal. Benchmarks são heurísticos e não constituem medida de inteligência. Dados inclusos são apenas de demonstração.
