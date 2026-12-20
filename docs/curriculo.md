# Currículo de desenvolvimento

## Ciclo principal: programação e infraestrutura de redes

O treinamento contínuo forma compreensão e diálogo desde os primeiros ciclos: as etapas `foundation` (`linguagem`) e `semantics` (`semantica`) abrem o ciclo, as trilhas técnicas em português `programacao` e `infra_redes` recebem peso 1,8 cada e `dialogue` fecha o ciclo com peso 2,8 para manter a conversa fresca no checkpoint.

Os materiais locais em `data/curriculum/programacao/` cobrem fundamentos, Python, engenharia de software e programação de rede. `data/curriculum/infra_redes/` cobre TCP/IP, endereçamento IPv4/IPv6, serviços, operação, segurança defensiva e diagnóstico. As páginas adquiridas ficam em subpastas `fontes/` com metadados e atribuição da URL de origem.

O ciclo `develop` busca quatro páginas técnicas por padrão, alternando entre documentação oficial do Python, MDN, NIC.br/IPv6.br e CERT.br. O cursor é salvo em `runs/organism/technical_work/sources.json`; a aquisição mantém o domínio do documento e respeita pausas solicitadas pelo servidor. A interface Windows permite alterar o lote ou desativar essa fonte.

Os temas padrão da Wikipédia são opcionais na interface: selecionar uma pasta EPUB não inicia a busca de artigos. A etapa livros está disponível no currículo e pode ser movida na aba Sequência curricular. A documentação técnica também pode ser desativada.

## Fontes técnicas

- Python: [tutorial em português](https://docs.python.org/pt-br/3/tutorial/), [sockets](https://docs.python.org/pt-br/3/library/socket.html), [endereços IP](https://docs.python.org/pt-br/3/library/ipaddress.html) e [asyncio](https://docs.python.org/pt-br/3/library/asyncio.html).
- Protocolos web: [documentação HTTP em português da MDN](https://developer.mozilla.org/pt-BR/docs/Web/HTTP), incluindo visão geral, métodos e códigos de status.
- IPv6 e infraestrutura da Internet no Brasil: [IPv6.br / NIC.br](https://ipv6.br/), com materiais de endereçamento, operação e laboratórios.
- Segurança de rede: [CERT.br](https://cartilha.cert.br/), incluindo boas práticas para redes e equipamentos.

O forrageador só baixa páginas de uma lista fixa dessas fontes. Cada arquivo preserva a URL de origem e tem um arquivo `.metadata.json` com data e hash. A pasta dinâmica `fontes/` fica fora do git; os materiais curriculares escritos e os links de referência permanecem versionados.

O currículo inclui os domínios de linguagem, diálogo, programação, infraestrutura de redes, semântica, raciocínio, matemática e ciências:

- `linguagem`: frases básicas, vocabulário e gramática simples.

- `linguagem/fontes`: verbetes do Priberam, Michaelis e Dicio obtidos pelo forrageador técnico, com URL de origem e metadados de cada página.
- `semantica`: conceitos, relações e significado.
- `matematica`: aritmética e operações básicas.
- `ciencias`: explicações introdutórias de física, biologia e química.
- dialogo: pares pergunta/resposta e lições de conversa. Os arquivos 01_dialogo_semantico.md e 03_conversa_compreensivel.md ensinam operações de significado, esclarecimento, confirmação e acompanhamento de contexto. 04_dialogo_cooperativo.md amplia a prática com reparo de mal-entendidos, restrições, formatos, resumos e calibração de certeza.
- `linguagem`: além de frases e gramática, `04_perguntas_e_respostas.md` treina palavras interrogativas, respostas curtas e completas, confirmação, negação e reformulação.
- semantica: alem das relações entre palavras, 04_compreensao_em_contexto.md e 05_inferencia_e_uso.md treinam referencia, inferencia, pressuposicao, implicatura, escopo, ambiguidade e intencao comunicativa.
- `raciocinio`: 12.000 exemplos gerados por `tools/generate_reasoning.py` — aritmética contextual, silogismos, analogias semânticas, sinonímia, negação e ordenação.
- `semantica/gerado/`: ~20 mil exemplos de `tools/generate_curriculum.py` — sinônimos, antônimos, categorias, analogias, definições e hiperônimos.
- `matematica/gerado/`: ~30 mil exemplos de `tools/generate_curriculum.py` — operações, tabuada, problemas, frações, porcentagem, sequências e comparação.
- `dialogo/gerado/`: pares QA conversacionais e técnicos, no formato usado pela aba Chat.

Para regenerar os corpus de raciocínio e de semântica/matemática:

```powershell
python tools/generate_reasoning.py
python tools/generate_curriculum.py
python tools/generate_dialogue.py
```

O gerador de diálogo produz pares em português no formato Pergunta/Resposta, incluindo conversa cotidiana, pedidos de esclarecimento, reparo de mal-entendidos, referências, inferências, pragmática, programação, Python e redes. O modelo continua sendo treinado nesse formato. Cada ciclo registra a perda de validação do domínio diálogo e mede QA top-1; a interface mostra essa métrica separada da avaliação geral. A maturação preserva exemplos de diálogo, linguagem, semântica, programação e redes no replay.

A perda de tokens não mede se uma resposta corresponde ao sentido da pergunta; a UI a identifica como `token loss`. Cada ciclo também alinha representações de perguntas às respostas correspondentes com exemplos negativos em lote e mede `QA top-1` num conjunto de pares reservado para validação. A aba Chat e o notebook geram a resposta diretamente com o modelo do checkpoint atual, no formato `Pergunta:/Resposta:` usado no treinamento, e exibem o texto como saiu — sem índice de respostas prontas, grounding, fallback ou filtro.

Os arquivos gerados ficam em `data/curriculum/<dominio>/gerado/` (ou `raciocinio/`) e são ignorados pelo git — regenere após um clone limpo.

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


## Sequencia de conteudos

A aba Sequencia curricular permite reordenar linguagem, semantica, raciocinio, conhecimento geral, programacao, redes, livros EPUB e dialogo. A ordem controla as etapas efetivas de treino em cada ciclo; etapas sem documentos sao ignoradas. O padrao termina com dialogo e coloca livros antes dele.

Na linha de comando, use --content-order com os nomes das etapas. Etapas omitidas entram depois das escolhidas para preservar um ciclo completo:

~~~powershell
python main.py develop --data data/curriculum --epub-dir "data/578 Livros" --content-order foundation semantics livros dialogue reasoning knowledge programacao infra_redes
~~~

Temas da Wikipédia e documentação técnica são aquisições opcionais na interface. Para treinar apenas com livros, deixe os temas vazios e a opção de documentação desligada.

## Acervo local de livros (EPUB)

O forrageador EPUB lê os livros de data/578 Livros capítulo a capítulo, na ordem alfabética. A cada ciclo extrai epub-per-cycle capítulos (mais epub-growth por geração), grava um feed-XXXXX.txt em data/livros e adiciona o conteúdo ao replay. O domínio livros tem uma etapa própria com peso 0,6, que pode ser movida na aba Sequência curricular.

```powershell
python main.py develop --data data/curriculum --epub-dir "data/578 Livros" --epub-per-cycle 5 --epub-growth 2 --steps 100
```

- O cursor fica em runs/organism/epub_work/feeder.json e retoma de onde parou, inclusive no meio de um livro.
- EPUBs corrompidos ou sem capítulos válidos são pulados automaticamente.
- Cada capítulo é truncado em 20.000 caracteres; o texto é extraído do XHTML do livro sem marcação.
- Quando o acervo acabar, o forrageador para de liberar arquivos e o treinamento continua só com o corpus já ingerido + replay.
- Funciona também no `evolve` com os mesmos argumentos.

## Fontes limpas no Hugging Face

O Aurora-PT é web crawl bruto (anúncios, e-commerce, SEO). Para texto confiável, o forrageador aceita qualquer dataset HF em parquet, com `--hf-config` (subset), `--hf-dir` (pasta de saída/domínio) e `--hf-title-field`:

### Wikipédia PT limpa (recomendado para conhecimento enciclopédico)

```powershell
python main.py develop --data data/curriculum data/wikipedia --hf-dataset wikimedia/wikipedia --hf-config 20231101.pt --hf-dir data/wikipedia --hf-title-field title --hf-per-cycle 20 --hf-growth 2 --steps 100
```

~1M artigos em português, texto já parseado (sem marcação wiki), colunas `title`/`text`. São só 6 shards — o corpus "acaba", então combine com outra fonte depois.

### FineWeb2 por_Latn (web de qualidade, escala)

```powershell
python main.py develop --data data/curriculum data/fineweb --hf-dataset HuggingFaceFW/fineweb-2 --hf-config por_Latn --hf-dir data/fineweb --hf-per-cycle 20 --hf-growth 2 --steps 100
```

66 shards de train, texto filtrado e deduplicado — muito mais limpo que Aurora-PT.

### Aurora-PT (grand, ruidoso)

```powershell
python main.py develop --data data/curriculum data/aurora --hf-dataset Itau-Unibanco/Aurora-PT --hf-per-cycle 20 --hf-growth 2 --steps 100
```

## Corpus web do Hugging Face (Aurora-PT)

O dataset [Itau-Unibanco/Aurora-PT](https://huggingface.co/datasets/Itau-Unibanco/Aurora-PT) contém ~265M textos em português já limpos, em shards parquet. O forrageador baixa apenas os shards necessários e libera um lote por ciclo:

```powershell
pip install datasets pyarrow huggingface_hub fsspec
python main.py develop --data data/curriculum data/aurora --hf-dataset Itau-Unibanco/Aurora-PT --hf-per-cycle 20 --hf-growth 2 --steps 100
```

- `--hf-per-cycle`: textos liberados por ciclo.
- `--hf-growth`: aumento do lote por geração.
- Os textos viram `data/aurora/feed-XXXXX.txt` e entram no domínio `aurora` do currículo.
- O cursor fica em runs/organism/hf_work/feeder.json e retoma de onde parou.

Você pode combinar com o dump da Wikipédia ou usá-lo sozinho. O Aurora-PT é a fonte principal recomendada por ser texto corrido, sem marcação wiki.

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

## GPU (CUDA)

O trainer detecta CUDA automaticamente. Para instalar o PyTorch com CUDA no Windows (RTX 50xx exige CUDA 12.8+):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

O wheel do PyPI (`torch` puro) é CPU-only — use o índice `cu130` (ou `cu128`). No código: TF32 ativado, cuDNN benchmark, autocast BF16 (sem GradScaler — `ORGANISM_FP16=1` volta para FP16+scaler) e batch size 16 na GPU (8 na CPU). `ORGANISM_COMPILE=1` habilita `torch.compile` (experimental no Windows).

## Colab / Google Drive

Todo o material pesado fica fora do git (`runs/`, `data/` exceto o seed de `data/curriculum/`, `*.epub`, `*.pt`). No Colab, monte o Drive e aponte os caminhos para lá — o progresso sobrevive entre sessões. No Windows local, o app e o `main.py` detectam o Drive montado (`Meu Drive`/`My Drive`) e usam por padrão a mesma pasta lógica do notebook:

- Colab: `/content/drive/MyDrive/organism/runs`
- Windows: `G:\Meu Drive\organism\runs` (a letra do Drive pode variar)
- Livros EPUB: `MyDrive/578 Livros` = `G:\Meu Drive\578 Livros`

```python
from google.colab import drive
drive.mount('/content/drive')
RUNS_DIR='/content/drive/MyDrive/organism/runs'
```

```powershell
python main.py develop --data data/curriculum --out "G:\Meu Drive\organism\runs" --epub-dir "G:\Meu Drive\578 Livros" --epub-per-cycle 6 --steps 100
```

- `--out` controla checkpoints, replay e cursores dos forrageadores (`runs/`).
- `--epub-dir`, `--hf-dir`, `--wiki-dump` e `--data` aceitam caminhos absolutos — livros, dumps e feeds podem viver no Drive.
- Cursores e o índice de arquivos usam chaves estáveis (`drive:`/`repo:`), então alternar entre Colab e Windows local continua a mesma linhagem de crescimento.
- O `TrainingRunLock` é um lock do sistema de arquivos local; o Drive não oferece lock distribuído. Alterne as máquinas — não rode Colab e Windows ao mesmo tempo no mesmo `runs/`.
- Para trazer o acervo local para o Drive: copie `data/578 Livros` e `data/curriculum` para a mesma estrutura de pastas.
