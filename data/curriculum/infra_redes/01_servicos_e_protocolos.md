# Servicos, protocolos e comunicação

TCP oferece um fluxo de bytes confiável e ordenado entre processos. Estabelece uma conexão, retransmite segmentos perdidos e controla fluxo e congestionamento; a aplicação ainda precisa definir como delimitar mensagens.

UDP oferece datagramas sem estabelecer por si so uma entrega confiável ou ordenada. Aplicacoes que precisam dessas garantias implementam recuperacao, ou escolhem um protocolo de transporte que as forneca.

Portas TCP e UDP identificam servicos associados a um host. Uma porta aberta indica que existe um processo aceitando conexões ou datagramas naquele endereço e protocolo; isso não prova que a aplicação ou o caminho completo estao saudaveis.

HTTP e um protocolo de aplicação cliente-servidor. A requisição contem metodo, alvo, cabecalhos e opcionalmente corpo; a resposta contem status, cabecalhos e corpo. Metodos como GET, POST, PUT e DELETE expressam intencoes diferentes.

Codigos HTTP 2xx indicam sucesso, 3xx redirecionamento, 4xx problema na requisição e 5xx falha no servidor ou gateway. O cliente deve interpretar o codigo junto com os cabecalhos e o corpo, sem assumir que todo status 200 significa que a tarefa de negocio foi concluida.

HTTPS e HTTP protegido por TLS. TLS pode fornecer confidencialidade, integridade e autenticação do servidor; o cliente precisa validar a cadeia do certificado, validade temporal e correspondencia do nome do host.

SSH oferece acesso remoto autenticado e canais seguros. Prefira chaves protegidas, restrinja usuários e origens de acesso, aplique atualizações e preserve logs de autenticação.

Uma VPN cria um canal protegido entre pontos ou usuários. Defina rotas, escopos de acesso, autenticação e DNS com cuidado; uma VPN conectada não garante que todos os servicos internos estejam acessiveis.

DHCP reduz configuração manual e evita conflitos quando escopos e reservas sao administrados corretamente. Se um equipamento não recebe configuração, verifique o enlace e a VLAN, o servidor ou relay, o escopo disponível e os logs do servico.

O caminho tipico de uma requisição web inclui resolucao DNS, escolha de endereço IPv4 ou IPv6, roteamento, conexão de transporte, negociacao TLS e intercambio HTTP. Essa ordem ajuda a localizar em qual etapa a falha comeca.

DNS pode falhar por nome digitado incorretamente, registro ausente, cache antigo, delegacao incorreta, servidor inacessivel ou política de firewall. Compare resolucao local e autoritativa, observe TTL e registre o servidor consultado.

Pergunta: um servidor responde ao ping, mas a aplicação não conecta. O que verificar? Resposta: confirme o DNS e o endereço usado, a rota, o protocolo e a porta, o firewall, o processo servidor, o certificado se houver TLS e os logs da aplicação.

Pergunta: o que um certificado TLS válido garante? Resposta: ajuda o cliente a autenticar a identidade correspondente ao nome consultado e a negociar proteção criptográfica; não prova que o servico e benigno nem que a aplicação esta segura.
