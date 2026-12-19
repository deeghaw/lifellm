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

Treine com o currículo, livros e temas da Wikipédia:

```powershell
python main.py develop --data data\curriculum --epub-dir "data\578 Livros" --epub-per-cycle 1 --wiki-topics "programação em Python" "redes de computadores" "IPv6" "DNS" --wiki-topic-per-cycle 4 --technical-per-cycle 4 --steps 100 --cycles 10
```

Use `--cycles` omitido para continuar até interrupção. O aplicativo oferece a opção de parada segura entre ciclos. Para retomar, execute o mesmo comando; os checkpoints, cursores e replay são persistidos.

Consulte o organismo atual com `python main.py current`. Para conversar com um checkpoint, use `python main.py chat --checkpoint ID --message "Olá"`.

Parâmetros úteis:

| Argumento | Função | Padrão |
|---|---|---:|
| `--steps` | orçamento de passos por etapa de treino | 100 |
| `--mature-steps` | passos de maturação sobre replay | 50 |
| `--grow-every` | crescer uma camada a cada N ciclos; 0 desativa | 3 |
| `--max-new-vocab` | limite de palavras adicionadas ao vocabulário por ciclo | 256 |
| `--max-new-ngrams` | limite de subtermos adicionados por ciclo | 64 |
| `--cycles` | ciclos a executar; se omitido, continua | contínuo |
| `--epub-per-cycle` / `--epub-growth` | capítulos EPUB e aumento por geração | 1 / 0 |
| `--wiki-topics` / `--wiki-topic-per-cycle` | consultas e artigos por ciclo | — / 4 |
| `--technical-per-cycle` | páginas oficiais de programação e redes por ciclo | 4 |
| `--hf-dataset` / `--hf-per-cycle` | datasets HF e itens por ciclo por fonte | — / 20 |
| `--out` | diretório de checkpoints, replay e estado | `runs/organism` |

## Crescimento incremental e preservação do aprendizado

O fluxo de `develop` mantém versões imutáveis ligadas por parentesco. O replay deduplica conteúdo e não tem limite de entradas por padrão. Cada ciclo percorre todos os documentos de treino arquivados; a partição estável de validação fica fora do gradiente. Não há teto de 2.000 documentos nem corte de batches no treino ou na destilação de crescimento. Os relatórios registram cobertura e quantos documentos antigos e novos entraram no treino. É possível configurar um limite de replay explicitamente ao instanciar `Lifecycle`, mas o CLI usa o arquivo completo. O tempo de cada ciclo cresce com o tamanho do acervo.

O crescimento automático é progressivo: adiciona uma camada residual MoE com quatro experts e roteamento top-2. As camadas antigas são copiadas, e a nova começa como identidade para preservar a função do modelo. Uma perda auxiliar balanceia o uso dos experts. O treino de crescimento atualiza apenas a camada nova usando todos os exemplos do replay de treino e destilação do checkpoint pai, sem teto de batches por padrão. O novo checkpoint só vira o atual quando a perda de validação por domínio não piora além da tolerância configurada. Candidatos rejeitados continuam salvos para auditoria; o checkpoint pai permanece ativo.

O parâmetro `--grow-every` controla a frequência, mas crescimento só é aceito com dados fixos de validação e exemplos de replay. Isso adapta crescimento progressivo, expansão de camadas, morfismo funcional por identidade e replay para aprendizado contínuo. Não é uma implementação do Progressive Growing of GANs, que foi proposto para GANs e resolução de imagens. Expansão por largura ou quantidade de cabeças está desativada no fluxo validado porque ainda exige uma migração de pesos que preserve a função.

O replay mantém todos os documentos que foram ingeridos, sem limite de entradas por padrão. Cada leitura de corpus ainda tem o teto de 100 mil documentos definido em `Corpus.load`; fontes maiores precisam ser processadas em lotes para que todo o material entre no replay. O arquivo `runs/organism/replay/replay.json` e o uso de memória crescem com o conteúdo; para escala maior, o armazenamento deve migrar para um índice e arquivos particionados. A avaliação mede retenção observável nos domínios testados, não consciência nem propriedades biológicas.

## Pastas importantes

- `organism/knowledge/`: corpus, tokenizer e conectores de conteúdo.
- `organism/learning/`: preparação de sequências, replay e treino.
- `organism/core/lifecycle.py`: ciclos, maturação e crescimento.
- `tools/windows_app.py`: interface desktop para Windows.
- `runs/organism/`: checkpoints, relatórios, replay e cursores locais.

Os benchmarks são heurísticos e não constituem medida de inteligência. Respeite as licenças e termos das fontes escolhidas.
