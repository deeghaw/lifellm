# Currículo de desenvolvimento

O ORGANISM agora possui um currículo inicial com cinco domínios:

- `linguagem`: frases básicas, vocabulário e gramática simples.
- `semantica`: conceitos, relações e significado.
- `matematica`: aritmética e operações básicas.
- `ciencias`: explicações introdutórias de física, biologia e química.
- `dialogo`: pares pergunta/resposta em JSONL.

Os arquivos estão em `data/curriculum/<dominio>/`.

## Wikipedia em português

Para baixar artigos da Wikipédia sem baixar o dump completo:

```powershell
python main.py wikipedia --query "inteligência artificial" --out data/wikipedia --pages 10
```

Para ciência:

```powershell
python main.py wikipedia --query "fotossíntese" --out data/wikipedia --pages 10
```

Para matemática:

```powershell
python main.py wikipedia --query "álgebra" --out data/wikipedia --pages 10
```

Os arquivos serão salvos em `data/wikipedia`. Depois, inclua esse diretório no treinamento:

```powershell
python main.py evolve --data data/curriculum data/wikipedia --cycles 3 --steps 100
```

## Dump local da Wikipédia

O script já inclui o download do dump da Wikipédia em português. Para baixar (arquivo grande, several GB; a descarga retoma se interrompida):

```powershell
python main.py fetch-dump
```

Isso salva em `data/dumps/ptwiki-latest-pages-articles-multistream.xml.bz2`. Para outro dump ou destino:

```powershell
python main.py fetch-dump --url https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2 --out data/dumps
```

Você também pode passar a URL direto no `--wiki-dump` — o script baixa automaticamente antes de alimentar o organismo:

```powershell
python main.py develop --data data/curriculum data/wikipedia --wiki-dump https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles-multistream.xml.bz2 --wiki-per-cycle 20 --wiki-growth 2 --steps 100
```

Ou aponte o arquivo local já baixado:

```powershell
python main.py develop --data data/curriculum data/wikipedia --wiki-dump data/dumps/ptwiki-latest-pages-articles-multistream.xml.bz2 --wiki-per-cycle 20 --wiki-growth 2 --steps 100
```

Como funciona:

1. Na primeira execução, o dump é convertido uma única vez para `runs/organism/wiki_work/articles.jsonl` (pode demorar para dumps grandes).
2. A cada ciclo, o alimentador extrai `wiki-per-cycle + wiki-growth * geração` artigos novos.
3. Os artigos viram arquivos `data/wikipedia/feed-XXXXX.txt` e entram no corpus cumulativo.
4. O progresso fica salvo em `runs/organism/wiki_work/feeder.json` — o dump continua de onde parou em sessões futuras.

Inclua `data/wikipedia` em `--data` para que todos os artigos já liberados continuem no corpus:

```powershell
python main.py develop --data data/curriculum data/wikipedia --wiki-dump data/dumps/ptwiki-latest-pages-articles-multistream.xml.bz2 --wiki-per-cycle 20 --steps 100
```

## Desenvolvimento contínuo

O comando `develop` executa um ciclo completo de desenvolvimento: aquisição de conhecimento, treinamento por domínio, maturação sobre replay e crescimento periódico.

```powershell
python main.py develop --data data/curriculum data/wikipedia --steps 100 --mature-steps 50 --grow-every 3
```

Para um número limitado de rodadas:

```powershell
python main.py develop --data data/curriculum --cycles 3 --steps 100
```

Para modo contínuo até interrupção manual:

```powershell
python main.py develop --data data/curriculum --steps 100 --grow-every 3
```

Para parar, pressione `Ctrl+C`. A geração atual fica salva e pode ser consultada com:

```powershell
python main.py current
```

## Observações

- O corpus deve ser pequeno no início; aumentar gradualmente.
- Para GPU/Colab, aumente `--steps` e o tamanho do modelo.
- O tokenizer atual é por palavras; para corpus grande, recomenda-se implementar BPE.
- Benchmarks continuam preliminares e não provam inteligência.
