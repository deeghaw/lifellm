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

Para modo contínuo de desenvolvimento até interrupção manual:

```bash
python main.py develop --data data/curriculum --steps 100 --mature-steps 50 --grow-every 3
```

Fonte principal de corpus: dataset [Itau-Unibanco/Aurora-PT](https://huggingface.co/datasets/Itau-Unibanco/Aurora-PT) (~265M textos em português, parquet). O forrageador baixa shards sob demanda e libera lotes por ciclo:

```bash
python main.py develop --data data/curriculum data/aurora --hf-dataset Itau-Unibanco/Aurora-PT --hf-per-cycle 20 --hf-growth 2 --steps 100
```

Para baixar o dump da Wikipédia em português (retomável):

```bash
python main.py fetch-dump
```

Para usar o dump mastigado aos poucos (URL ou arquivo local):

```bash
python main.py develop --data data/curriculum data/wikipedia --wiki-dump data/dumps/ptwiki-latest-pages-articles-multistream.xml.bz2 --wiki-per-cycle 20 --wiki-growth 2 --steps 100
```

O progresso do dump fica em `runs/organism/wiki_work/` e os artigos liberados em `data/wikipedia/feed-*.txt`.

O comando `develop` executa treinamento, maturação e crescimento no mesmo organismo.

O ID da geração atual é salvo em `runs/organism/current.json`. Consulte com:

```bash
python main.py current
```

O modo contínuo mantém uma única entidade acumulativa: o mesmo checkpoint é atualizado a cada rodada, sem criar novos IDs. O histórico de métricas fica dentro do checkpoint.

Para treinar o organismo atual sem informar o ID:

```bash
python main.py cycle --data data/curriculum --steps 100
```

Para crescer o organismo atual:

```bash
python main.py grow --layers 1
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
