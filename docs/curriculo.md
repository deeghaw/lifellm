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

## Ciclo automático

O comando `evolve` executa:

1. Gênese.
2. Ciclo de treinamento.
3. Crescimento estrutural.
4. Novo ciclo com replay cumulativo.
5. Salvamento de checkpoints e relatórios.

Exemplo:

```powershell
python main.py evolve --data data/curriculum --cycles 3 --steps 100 --grow-every 1
```

Cada ciclo cria uma nova geração. O replay armazenado em `runs/organism/replay/replay.json` permite reutilizar conhecimentos anteriores e reduzir o esquecimento catastrófico.

## Observações

- O corpus deve ser pequeno no início; aumentar gradualmente.
- Para GPU/Colab, aumente `--steps` e o tamanho do modelo.
- O tokenizer atual é por palavras; para corpus grande, recomenda-se implementar BPE.
- Benchmarks continuam preliminares e não provam inteligência.
