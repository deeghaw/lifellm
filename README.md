# ORGANISM

Plataforma experimental em Python e PyTorch para adquirir textos, treinar um modelo causal compacto, acompanhar métricas e preservar checkpoints.

## Aplicativo para Windows

Na pasta do projeto, abra **Abrir ORGANISM.bat**. O aplicativo desktop permite:

- escolher uma ou mais pastas de corpus e ajustar os parâmetros do treino;
- coletar artigos da Wikipédia em português por temas e, opcionalmente, processar um dump local;
- ler capítulos de livros EPUB e consumir datasets do Hugging Face;
- gerar o currículo, baixar o dump da Wikipédia e iniciar o treinamento;
- conversar em uma aba Chat com a geração mais recente salva;
- acompanhar aquisição, geração, perda de avaliação e saída dos scripts ao vivo;
- pedir parada segura depois que o ciclo atual salvar o checkpoint.

O aplicativo usa Tkinter, incluído na distribuição oficial do Python para Windows. Se o ambiente `.venv` existir, o launcher o usa automaticamente.
Também pode ser aberto pelo terminal com `pythonw tools\windows_app.py`.

### Preparar pela primeira vez

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Para usar uma GPU NVIDIA, instale a versão de PyTorch com CUDA compatível com seu driver seguindo o seletor oficial do PyTorch. O treinamento detecta CUDA automaticamente. Em GPU, usa BF16 quando disponível, TF32 e AdamW fused; em CPU, usa precisão FP32.

## Fontes de conteúdo

- **Currículo local:** `data/curriculum`, com trilhas principais de programação em Python e infraestrutura de redes, apoiadas por linguagem, semântica, matemática, ciências e diálogo.
- **Documentação técnica:** quatro páginas por ciclo, alternando entre Python, MDN, NIC.br/IPv6.br e CERT.br. Os arquivos mantêm atribuição, metadados e cursores; consulte os termos publicados por cada fonte.
- **Wikipédia por temas:** o app prioriza programação, Linux, redes, TCP/IP, IPv6, DNS, roteamento e segurança de redes. Os artigos são baixados em lotes durante os ciclos. O coletor limita a frequência das chamadas, envia um identificador do projeto, respeita `Retry-After` e retoma o artigo após uma falha temporária.
- **Dump da Wikipédia:** o botão do aplicativo baixa o dump em `data/dumps`. Selecione o arquivo `.bz2` no painel de fontes para liberar artigos por ciclo.
- **Livros EPUB:** selecione a pasta do acervo. O leitor percorre capítulos e retoma o cursor salvo.
- **Hugging Face Datasets:** informe um ou mais identificadores separados por vírgula, configuração opcional e campo de título. Os shards Parquet são lidos em lotes.

Os conectores gravam o conteúdo em `data/` e o estado de aquisição em `runs/organism/`. Os arquivos locais e checkpoints ficam fora do git.
O comando de treino mantém um bloqueio por pasta de saída para impedir que dois processos escrevam no mesmo checkpoint ao mesmo tempo.

## Linha de comando

Gere os dados curriculares:

```powershell
python tools\generate_reasoning.py
python tools\generate_curriculum.py
python tools\generate_dialogue.py
```

Treine com o currículo e temas da Wikipédia (o exemplo inclui a biblioteca EPUB opcional):

```powershell
python main.py develop --data data\curriculum --epub-dir "data\578 Livros" --epub-per-cycle 1 --wiki-topics "programação em Python" "redes de computadores" "IPv6" "DNS" --wiki-topic-per-cycle 4 --technical-per-cycle 4 --steps 100 --cycles 10
```

Use `--cycles` omitido para continuar até interrupção. O aplicativo oferece a opção de parada segura entre ciclos. Para retomar, execute o mesmo comando; os checkpoints, cursores e replay são persistidos.

Consulte o organismo atual com `python main.py current`. Para conversar com um checkpoint, use `python main.py chat --checkpoint ID --message "Olá"`.

Parâmetros úteis:

| Argumento | Função | Padrão |
|---|---|---:|
| `--steps` | orçamento base de passos por etapa de treino (multiplicado pelo peso do estágio) | 100 |
| `--mature-steps` | orçamento de passos de maturação sobre replay | 50 |
| `--grow-every` | crescer a cada N ciclos; 0 desativa | 3 |
| `--grow-mode` | modo de crescimento: `moe`, `layers`, `experts`, `ffn`, `dmodel` | `moe` |
| `--grow-delta` | unidades adicionadas em `experts`/`ffn` | 1 |
| `--grow-repeat` | fator de duplicação em `dmodel` | 2 |
| `--grow-boost` | impulso temporário de logits dos experts novos durante a destilação | 3.0 |
| `--max-d-ff` | teto de `d_ff` para crescimento em largura | 8192 |
| `--max-new-vocab` | limite de palavras adicionadas ao vocabulário por ciclo | 256 |
| `--max-new-ngrams` | limite de subtermos adicionados por ciclo | 64 |
| `--replay-sample-size` | documentos de replay por ciclo; `0` usa o arquivo completo | 2000 |
| `--growth-distill-batches` | teto de batches na destilação de crescimento; `0` sem teto | 100 |
| `--epoch-max-batches` | teto adicional de batches por época de treino; vazio sem teto | sem teto |
| `--eval-docs-per-domain` | documentos de validação por domínio | 512 |
| `--cycles` | ciclos a executar; se omitido, continua | contínuo |
| `--epub-per-cycle` / `--epub-growth` | capítulos EPUB e aumento por geração | 1 / 0 |
| `--wiki-topics` / `--wiki-topic-per-cycle` | consultas e artigos por ciclo | — / 4 |
| `--technical-per-cycle` | páginas oficiais de programação e redes por ciclo | 4 |
| `--hf-dataset` / `--hf-per-cycle` | datasets HF e itens por ciclo por fonte | — / 20 |
| `--out` | diretório de checkpoints, replay e estado | `runs/organism` |

## Crescimento incremental e preservação do aprendizado

O fluxo de `develop` mantém versões imutáveis ligadas por parentesco. O replay deduplica conteúdo e não tem limite de entradas por padrão, mas cada ciclo treina no máximo `--replay-sample-size` documentos de treino (2000 por padrão) e a partição estável de validação fica fora do gradiente. Cada estágio recebe um orçamento fixo de atualizações do otimizador (`steps × peso do estágio`), independente do tamanho do acervo, e a maturação também tem orçamento fixo de passos. Os relatórios registram cobertura, atualizações por estágio e quantos documentos antigos e novos entraram no treino. Com os padrões, o custo por ciclo deixa de crescer junto com o replay arquivado e a destilação de crescimento fica limitada a 100 batches; a profundidade e o vocabulário do modelo ainda podem aumentar com o crescimento, mas o trabalho de cada ciclo permanece limitado. Use `--replay-sample-size 0` ou `--growth-distill-batches 0` apenas quando quiser o comportamento sem limite.

O crescimento automático é progressivo e oferece cinco modos via `--grow-mode`:

- `moe` (padrão): adiciona uma camada residual MoE com quatro experts e roteamento top-2.
- `layers`: adiciona uma camada residual densa.
- `experts`: adiciona experts às camadas MoE existentes (largura esparsa). Experts novos começam como cópias ruidosas de experts antigos com logit de roteador levemente menor; durante a destilação um impulso temporário de logits garante que recebam tokens e aprendam a função do professor.
- `ffn`: alarga `d_ff` com unidades ocultas novas iniciadas em zero — preservação exata da função.
- `dmodel`: duplica `d_model` e `n_heads` por fator `--grow-repeat` (Net2Net por canal). Consumidores dividem pesos por k, produtores replicam saídas e a atenção é duplicada por cabeça, preservando a função; o head é desempilhado (`head_tied=False`) porque os pesos empatados não admitem a transformação exata. Ruído pequeno quebra a simetria entre canais duplicados.

As camadas antigas são copiadas, e as unidades novas começam como identidade para preservar a função do modelo. Uma perda auxiliar balanceia o uso dos experts. O treino de crescimento atualiza apenas os parâmetros novos usando o replay de treino do ciclo e destilação do checkpoint pai, com teto padrão de 100 batches (`--growth-distill-batches`; use `0` para remover o teto). O novo checkpoint só vira o atual quando a perda de validação por domínio não piora além da tolerância configurada; nos modos `layers`, `moe` e `ffn` também se exige erro de identidade abaixo de 1e-5. Candidatos rejeitados continuam salvos para auditoria; o checkpoint pai permanece ativo.

O parâmetro `--grow-every` controla a frequência. Crescimento só é aceito com dados fixos de validação e exemplos de replay. Isso adapta crescimento progressivo, expansão por profundidade e largura, morfismo funcional por identidade e replay para aprendizado contínuo. Não é uma implementação do Progressive Growing of GANs, que foi proposto para GANs e resolução de imagens.

O replay é persistido de forma particionada em `runs/organism/replay/`: `index.json` guarda metadados (digests, domínio, origem, arquivo e linha do shard) e `shards/shard_*.jsonl` guardam texto e ids de token já codificados. Como o vocabulário só cresce por acréscimo, os ids permanecem válidos entre ciclos e o treino não retokeniza o acervo. Arquivos-fonte já ingeridos são reconhecidos por tamanho e data de modificação, então cada ciclo lê apenas conteúdo novo. Entradas migradas de um `replay.json` antigo não têm ids e são codificadas sob demanda em memória. Um replay antigo em `replay.json` é importado automaticamente na primeira carga. `Corpus.load` ainda tem o teto de 100 mil documentos por chamada; fontes maiores precisam ser processadas em lotes. O uso de memória do índice cresce com o conteúdo; para escala maior, o índice deve migrar para um armazenamento próprio. Ao fim de cada ciclo, maturação e crescimento, o lifecycle libera caches derivados (ids tokenizados em memória, cache de encoding e cache de tensores CUDA não utilizados) sem tocar no replay, nos checkpoints ou no estado do otimizador — liberar memória entre ciclos não prejudica o modelo em desenvolvimento, pois todo o conhecimento persistido está em disco. A avaliação mede retenção observável nos domínios testados, não consciência nem propriedades biológicas.

## Pastas importantes

- `organism/knowledge/`: corpus, tokenizer e conectores de conteúdo.
- `organism/learning/`: preparação de sequências, replay e treino.
- `organism/core/lifecycle.py`: ciclos, maturação e crescimento.
- `tools/windows_app.py`: interface desktop para Windows.
- `runs/organism/`: checkpoints, relatórios, replay e cursores locais.

Os benchmarks são heurísticos e não constituem medida de inteligência. Respeite as licenças e termos das fontes escolhidas.
