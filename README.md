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

## Mudanças no fluxo de crescimento e treino

As métricas fornecidas mostram melhoria geral na avaliação, com oscilações entre ciclos. Ao mesmo tempo, o vocabulário crescia aproximadamente 2.500 tokens por ciclo e o corpus de replay recebia repetidamente os mesmos documentos. Agora:

- o replay é retomado entre sessões, deduplica conteúdo idêntico mesmo vindo de arquivos diferentes e mantém até 20 mil entradas;
- tokens novos são extraídos dos documentos recém-chegados, com limites configuráveis, reduzindo a expansão de parâmetros e o trabalho de contagem;
- estados do otimizador são migrados ao expandir vocabulário ou arquitetura, preservando o treino anterior;
- sequências já codificadas são compartilhadas entre etapas, o DataLoader usa memória pinada na GPU e minibatches menores que o batch completo também treinam;
- BF16 é usado quando suportado; outros dispositivos CUDA usam FP16 com scaler.

As perdas por domínio continuam sendo indicadores distintos: a perda de literatura e a de conhecimento não devem ser inferidas da média global. Acompanhe a avaliação e cada etapa no log antes de aumentar a frequência de crescimento ou a quantidade de conteúdo por ciclo.

## Pastas importantes

- `organism/knowledge/`: corpus, tokenizer e conectores de conteúdo.
- `organism/learning/`: preparação de sequências, replay e treino.
- `organism/core/lifecycle.py`: ciclos, maturação e crescimento.
- `tools/windows_app.py`: interface desktop para Windows.
- `runs/organism/`: checkpoints, relatórios, replay e cursores locais.

Os benchmarks são heurísticos e não constituem medida de inteligência. Respeite as licenças e termos das fontes escolhidas.
