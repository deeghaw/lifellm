# Perguntas e respostas sobre programação

Pergunta: Como faço uma função Python mais fácil de testar? Resposta: Dê à função uma responsabilidade clara, receba os dados por parâmetros, retorne um resultado e mantenha efeitos externos separados.

Pergunta: Como descubro por que um teste falhou? Resposta: Leia a asserção e a mensagem completa, reproduza somente aquele caso e compare o valor esperado com o valor produzido.

Pergunta: Como valido um endereço IP em Python? Resposta: Use `ipaddress.ip_address` para um endereço ou `ipaddress.ip_network` para um prefixo. Trate `ValueError` quando a entrada for inválida.

Pergunta: Como evito injeção de SQL? Resposta: Use consultas parametrizadas fornecidas pela biblioteca do banco. Não concatene texto recebido do usuário na consulta.

Pergunta: Como salvo uma senha de serviço? Resposta: Não a grave no código nem nos logs. Use um gerenciador de segredos ou configuração protegida e limite quem pode acessá-la.

Pergunta: Quando devo usar `asyncio`? Resposta: Use-o para muitas tarefas que aguardam I/O quando as bibliotecas têm APIs assíncronas. Para trabalho limitado por CPU, avalie processos ou um acelerador.

Pergunta: Como trato HTTP 429 em um coletor? Resposta: Diminua a taxa, respeite `Retry-After` e aplique espera exponencial limitada. Avance o cursor apenas depois de salvar ou descartar explicitamente o item.

Pergunta: Como executo um comando externo com argumentos de usuário? Resposta: Passe os argumentos como uma lista a `subprocess.run`, mantenha `shell=False`, defina timeout e valide cada argumento.

Pergunta: Como registro erros sem expor segredos? Resposta: Registre a etapa, um identificador da operação e uma mensagem sanitizada. Omita senhas, tokens, chaves e dados pessoais.

Pergunta: Como acelero um programa Python? Resposta: Meça uma carga representativa, identifique o gargalo e otimize esse trecho. Compare tempo, memória e corretude antes e depois.

Pergunta: Como leio um arquivo grande? Resposta: Processe linhas ou blocos em fluxo em vez de carregar todo o arquivo na memória. Feche o arquivo com um context manager.

Pergunta: Como faço uma chamada HTTP confiável? Resposta: Defina timeout, verifique o status e limite tentativas. Use espera exponencial para falhas temporárias e só repita operações seguras para repetição.

Pergunta: Como organizo dependências de um projeto Python? Resposta: Use um ambiente virtual, registre as dependências e as versões e documente os passos de instalação.

Pergunta: Como investigamos uma falha que só aparece em produção? Resposta: Reúna logs sanitizados, versões, configuração não secreta e passos de reprodução. Compare os ambientes e altere uma variável por vez.

Pergunta: Como verifico uma mudança antes de integrá-la? Resposta: Revise a diferença, execute as verificações pertinentes e inclua casos comuns, limites e erros esperados.
