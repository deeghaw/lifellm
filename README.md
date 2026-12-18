# ORGANISM

Plataforma experimental em Python/PyTorch para criar organismos neurais do zero, treinar checkpoints cumulativos, crescer arquiteturas e preservar linhagem.

## Instalação

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Execução local

```bash
python main.py genesis --data data/ptbr --steps 50
python main.py cycle --parent ID --data data/ptbr --steps 50
python main.py grow --parent ID --layers 1
python main.py chat --checkpoint ID --message "Olá"
```

O layout `runs/organism/checkpoints` guarda checkpoints, genomas e tokenizer. Cada geração possui diretório próprio.

## Ciclo evolutivo e currículo

O projeto agora possui currículo por domínio em `data/curriculum`:

- linguagem
- semântica
- matemática
- ciências
- diálogo

Para executar múltiplas gerações automaticamente:

```bash
python main.py evolve --data data/curriculum --cycles 3 --steps 100
```

Para baixar artigos da Wikipédia em português:

```bash
python main.py wikipedia --query "fotossíntese" --out data/wikipedia --pages 10
```

Depois inclua o diretório no treinamento:

```bash
python main.py evolve --data data/curriculum data/wikipedia --cycles 3 --steps 100
```

O replay cumulativo fica em `runs/organism/replay/replay.json`.

## Testes

```bash
pytest -q
```

## Colab

Abra `organism.ipynb`. Substitua a URL de clone pelo repositório real. O notebook detecta CUDA, cria corpus de demonstração e executa ciclos com crescimento.

## Limitações

A primeira versão é propositalmente compacta. A expansão de largura ainda não possui conversão segura de pesos para dimensões incompatíveis; a expansão de camadas é a estratégia reproduzível principal. Benchmarks são heurísticos e não constituem medida de inteligência. Dados inclusos são apenas de demonstração.
