# Programacao de rede

Um socket e um ponto de comunicação entre processos. TCP fornece um fluxo confiável e ordenado de bytes; UDP envia datagramas sem garantir entrega, ordem ou retransmissão pela camada de transporte.

TCP e um fluxo de bytes, não uma sequência de mensagens da aplicação. Um receptor deve lidar com leituras parciais, delimitacao de mensagens, encerramento da conexão e timeouts.

Em Python, `socket.create_connection((host, porta), timeout=...)` resolve nomes e tenta endereços IPv4 e IPv6. Feche o socket com um context manager ou bloco `finally` e valide a entrada antes de conectar.

Uma conexão de rede pode falhar por DNS, rota, firewall, porta fechada, timeout, certificado ou protocolo incompatível. Registre o destino logico, a etapa e o erro sem expor dados sensíveis.

Uma API HTTP usa metodos, cabecalhos, códigos de status e um corpo. O cliente deve definir timeout, verificar o status, limitar o tamanho lido e interpretar a codificação informada.

Uma resposta HTTP 429 indica limitacao de requisições. Reduza a taxa, respeite `Retry-After` quando enviado e aplique espera exponencial para novas tentativas. Não repita indefinidamente erros permanentes como muitos 4xx.

TLS autentica o servidor usando certificados e protege a confidencialidade e integridade do tráfego. Não desative a verificacao de certificado para contornar um erro; corrija a cadeia confiável, o nome do host ou o relogio do sistema.

Use `asyncio` quando muitas operações aguardam I/O e a biblioteca utilizada oferece APIs assincronas. Concorrencia não torna CPU-bound mais rapida por si so, e tarefas precisam de limites e cancelamento adequado.

Não concatene entrada do usuário em consultas SQL, comandos de shell, URLs ou cabecalhos. Use parametros, codificação apropriada e listas de destinos permitidos.

Pergunta: quando usar TCP ou UDP? Resposta: use TCP quando a aplicação precisa de um fluxo confiável e ordenado; UDP pode servir a protocolos que implementam sua propria recuperacao ou privilegiam datagramas sem conexão, desde que as perdas sejam tratadas.

Pergunta: uma requisição HTTP expirou. Devo repetir imediatamente? Resposta: nao. Use timeout, limite o numero de tentativas, aplique espera exponencial e verifique se a operação pode ser repetida sem duplicar efeitos.
