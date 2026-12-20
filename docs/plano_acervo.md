# Plano de acumulação de acervo pós-Wikipédia

Objetivo: depois que as fontes Wikipedia (HF `wikimedia/wikipedia`, dump local e feeder por temas) forem absorvidas ou se mostrarem insuficientes, manter o suprimento de texto novo com autonomia de pesquisa — o organismo propõe tópicos, busca na internet e incorpora o material ao replay, sempre com metadados de origem e licença.

## Estado atual dos forrageadores

| Fonte | Implementação | Saída/domínio | Limite |
|---|---|---|---|
| Wikipedia por temas | `knowledge/topicforager.py` | `data/wikipedia` / `wikipedia` | tópicos fixos por CLI |
| Dump Wikipedia | `knowledge/wikidump.py` | `data/wikipedia` / `wikipedia` | arquivo finito |
| Hugging Face datasets | `knowledge/hfforager.py` | `data/<dir>` / domínio da pasta | qualquer repo parquet |
| EPUB local | `knowledge/epubforager.py` | `data/livros` / `livros` | acervo finito |
| Docs técnicas | `knowledge/technicaldocs.py` | `data/curriculum/*/fontes` | lista fixa de fontes |
| Dicionários de português | `knowledge/technicaldocs.py` | `data/curriculum/linguagem/fontes` | verbetes fixos em dicionários online |

Todos seguem o mesmo contrato: cursor em `runs/<stage>_work/`, grava `feed-XXXXX.txt` + `.metadata.json`, entra no replay com deduplicação por `content_digest` e é cortado em chunks por `sequences()` no treino.

## Fase 1 — Fontes para depois da Wikipédia

Priorizar texto limpo, em português, com licença permissiva e volume grande o suficiente para não acabar em poucas semanas de Colab.

### 1.1 Corpus web de qualidade (HF)

- **FineWeb2 `por_Latn`** (`HuggingFaceFW/fineweb-2`) — 66 shards de treino, texto filtrado e deduplicado. Já documentado em `docs/curriculo.md`. É a primeira fonte a ativar quando a Wikipédia acabar.
- **HPLT** (`HPLT/hplt-clean` ou variantes `por`/`por_Latn` quando disponíveis) — corpus web multilíngue com limpeza editorial; verificar no hub quais configs de português existem antes de usar `--hf-config`.
- **OSCAR / mC4** — só como último recurso: volume enorme mas mais ruidoso; exige a Fase 3 (filtro de qualidade) antes de entrar no replay.
- **SlimPajama / RedPajama PT** — alternativa se FineWeb2 não cobrir o domínio desejado.

Regra prática: uma fonte só entra no `--hf-dataset` depois de amostrar 50 itens e conferir manualmente que são prosa em português, não navegação, SEO ou spam.

### 1.2 Literatura e referência

- **Domínio Público / Project Gutenberg em português** — literatura clássica; baixar via HF (`.../portuguese` mirrors) ou Gutenberg diretamente, converter para texto plano e alimentar como `livros` ou novo domínio `literatura`.
- **Wikibooks e Wikiversity (pt)** — mesmo conector da Wikipédia (`wikipedia.py` aceita `--wiki-dump` por projeto ou consulta por temas); conteúdo didático estruturado, ideal para trilhas `programacao` e `infra_redes`.
- **Wikidata (pt)** — tripletas estruturadas (sujeito–relação–objeto); converter para frases "X é Y" gera QA factual barato para `semantica`/`dialogo`.

### 1.3 Domínio técnico

- **Stack Exchange dump** (Stack Overflow em português é pequeno; considerar `pt.stackoverflow` se existir, senão SO em inglês filtrado por tags `python`, `networking`, `ipv6`) — perguntas e respostas reais são o formato mais próximo de diálogo técnico.
- **MDN completo + docs oficiais** — estender `technicaldocs.py` de lista fixa para fila de URLs descobertas a partir dos links internos das páginas já baixadas (crawl com profundidade 1).
- **RFCs/IETF em português e inglês** — texto normativo denso; usar com parcimônia e peso baixo no currículo.

### 1.4 Notícias e atualidade

- **RSS de veículos brasileiros** (G1, Folha, Agência Brasil) — manchetes + leads; atualidade lexical, mas exige filtro forte de publicidade e deduplicação.
- **Repositórios de QA em português** — por exemplo datasets de perguntas frequentes de serviços públicos (quando existirem em HF), no formato `Pergunta:/Resposta:` que o chat já entende.

## Fase 2 — Autonomia de pesquisa em tópicos

Hoje `attach_topics` recebe uma lista fixa. A evolução proposta é um **forrageador explorador** (`TopicExplorerFeeder`):

1. **Semente**: fila inicial com os temas técnicos atuais (programação, redes, DNS, IPv6, segurança) + temas gerais do currículo.
2. **Expansão**: para cada artigo baixado, extrair os links internos da Wikipédia (API `action=query&list=links` ou parsing do wikitext) e enfileirar os títulos com score.
3. **Priorização**: score = relevância ao domínio do currículo (dicionário de termos por domínio, reaproveitando `_terms`/`ALIASES` de `grounding.py`) + novidade (artigos nunca visitados) − penalidade por artigo já muito linkado (popularidade ≠ novidade).
4. **Orçamento**: `per_cycle` artigos por ciclo, `growth` por geração, pausa de cortesia (`Retry-After`, identificador do projeto) e teto diário de requisições para não abusar da API.
5. **Saída**: mesmo contrato dos outros feeders — `feed-XXXXX.txt` em `data/wikipedia` ou `data/pesquisa`, `.metadata.json` com URL/título/data, cursor em `runs/research_work/`.
6. **Guarda-corpos**: bloquear categorias sensíveis, listas de desambiguação e páginas stub; artigos com menos de N bytes úteis são pulados.

Interface sugerida no CLI: `--research-topics "..." --research-per-cycle 4 --research-depth 2` e no app Windows um campo "Tópicos de pesquisa" com botão "Sugerir a partir do replay" (minerar os documentos mais frequentes do replay como sementes).

## Fase 3 — Esteira de qualidade (pré-replay)

Nenhuma fonte nova entra direto no replay. Pipeline mínimo:

1. **Detecção de idioma**: descartar o que não for português (fastText `lid.176` ou `lingua`/`cld3`; verificar dependência leve antes de adicionar).
2. **Limpeza**: remover boilerplate (nav, rodapé, "compartilhe", "cookie"), normalizar whitespace — o `Tokenizer.normalize` já colapsa espaços, mas a limpeza de HTML/nav vem antes.
3. **Deduplicação**: `content_digest` já pega cópias exatas; para quase-duplicatas, MinHash em shingles de 5 tokens com limiar ~0.8 (biblioteca `datasketch` ou implementação simples).
4. **Filtro de comprimento**: descartar documentos < 200 chars ou > 20k sem estrutura; chunking já cuida do resto.
5. **Sanitização**: remover e-mails, telefones, tokens/chaves aparentes (regex de segredos) e PII óbvia antes de gravar.
6. **Classificação de domínio**: dicionário de termos por domínio (ou classificador linear sobre `_terms`) atribui `domain` ao `Document`; documentos sem domínio claro vão para `geral`/`conhecimento` com peso baixo.

## Fase 4 — Escalonamento no ciclo de vida

- Cada feeder declara `domain` preferencial e `quota` por ciclo; `_sample_rehearsal` já tem quotas por domínio — estender para reservar fatia para `pesquisa` sem sufocar `programacao`/`infra_redes`/`dialogo`.
- Manter o holdout estável por domínio: cada domínio novo precisa de ≥ 5 documentos de validação antes de influenciar o portão de crescimento.
- Crescimento continua conservador: só aceitar camada nova se `eval_by_domain` não regredir — fontes ruidosas vão reprovar candidatas naturalmente, o que é o comportamento desejado.
- Ordem de ativação sugerida no Colab: primeiro FineWeb2 (qualidade) + explorador de tópicos (autonomia); Aurora-PT e OSCAR só depois da esteira da Fase 3 estar ligada.

## Fase 5 — Métricas e governança

Relatórios por ciclo já gravam `eval_by_domain`, `replay_domain_counts` e `association_top1`. Adicionar/acompanhar:

- **Acervo por domínio**: documentos e tokens por domínio no replay (relatório já tem `replay_domain_counts`; estender com tokens).
- **Novidade real**: % de documentos novos por ciclo que não são quase-duplicatas (amostra MinHash).
- **Qualidade de amostra**: a cada N ciclos, gravar 10 documentos aleatórios do replay em `runs/audit/` para revisão humana.
- **Licenças**: cada `.metadata.json` registra URL e licença quando conhecida; manter tabela em `docs/fontes.md` com termos de uso por fonte (Wikipédia CC BY-SA, FineWeb2, Gutenberg domínio público etc.).
- **Sinais de saturação**: quando `eval_loss` de um domínio estabilizar por K ciclos e `association_top1` do diálogo parar de subir, a fonte daquele domínio provavelmente já foi absorvida — rebaixar sua quota e subir a do explorador.

## Marcos

1. **M1 — Sementes ricas**: conteúdo de `linguagem`, `semantica` e `dialogo` iniciais commitado (feito nesta revisão) + geradores rodando no notebook — diálogo utilizável desde o primeiro checkpoint.
2. **M2 — Pós-Wikipédia**: FineWeb2 `por_Latn` ativo no notebook com `--hf-config por_Latn` e explorador de tópicos implementado.
3. **M3 — Esteira**: Fase 3 integrada ao feeder HF e ao explorador; auditoria semanal de amostras.
4. **M4 — Autonomia**: sementes mineradas do próprio replay + expansão por links; quotas dinâmicas por saturação de domínio.

## Notas de implementação

- Reusar `Corpus.load`/`sequences`/`ReplayBuffer` sem mudança de contrato: todo feeder novo só precisa gravar `feed-*.txt` em diretório de dados e manter cursor JSON.
- O explorador deve rodar como feeder (dentro do ciclo), não como processo separado, para herdar lock, cursores e métricas.
- Custo: cada artigo da API de links custa 1 requisição; com `per_cycle=4` e expansão limitada a títulos relevantes, o volume fica na casa de dezenas de requisições/dia — compatível com os limites de uso da Wikimedia.
- Nada disso substitui curadoria: o portão de crescimento e o holdout por domínio continuam sendo o árbitro final de qualidade.
