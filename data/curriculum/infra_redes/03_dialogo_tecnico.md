# Perguntas e respostas sobre infraestrutura de redes

Pergunta: Um nome não resolve no DNS. O que verifico? Resposta: Confirme o nome, o resolvedor consultado, a resposta e o TTL. Compare a resolução local com a de um resolvedor autorizado e verifique a conectividade até ele.

Pergunta: O endereço IP responde, mas o serviço não conecta. O que verifico? Resposta: Confira a rota, o protocolo e a porta, regras de firewall e se o serviço está escutando. Depois compare o teste no cliente e no servidor.

Pergunta: O que significa ter perda de pacotes? Resposta: Alguns pacotes de teste ou de tráfego não chegaram ao destino observado. Verifique enlace, congestionamento, erros de interface, caminho e se o teste está sendo filtrado.

Pergunta: Como diferencio uma falha de rota de uma falha de DNS? Resposta: Teste primeiro a resolução do nome e registre o endereço retornado. Se o nome resolve, investigue rota, filtros e porta usando esse endereço.

Pergunta: O que significa uma rota padrão? Resposta: É a rota usada quando a tabela não contém um caminho mais específico para o destino. Em uma rede local, normalmente aponta para o gateway.

Pergunta: Como verifico conectividade TCP em uma porta no Windows? Resposta: Use `Test-NetConnection nome-ou-IP -Porta numero` no PowerShell e confira o endereço resolvido e o resultado da conexão.

Pergunta: Como verifico uma porta que deveria estar escutando no Linux? Resposta: Use `ss -lntup` para listar sockets locais e confira o endereço, o protocolo, a porta e o processo associado.

Pergunta: Um ping falha. O destino está fora do ar? Resposta: Não necessariamente. ICMP pode ser filtrado; verifique também rota, protocolo e porta da aplicação e consulte os logs do serviço.

Pergunta: O que devo observar numa captura de pacotes? Resposta: Observe DNS, estabelecimento de conexão, retransmissões, resets e tempos. Capture apenas tráfego autorizado e proteja o arquivo da captura.

Pergunta: Como planejo uma mudança de firewall? Resposta: Registre origem, destino, protocolo, porta e justificativa. Salve a configuração anterior, teste o fluxo autorizado e prepare um rollback.

Pergunta: Uma VPN conectou, mas o servidor interno não abre. O que verifico? Resposta: Confira rotas recebidas, DNS, política de acesso, firewall e disponibilidade do servidor. O túnel ativo não garante que cada serviço esteja acessível.

Pergunta: O que o NAT garante? Resposta: NAT traduz endereços entre domínios de rede. Ele não substitui firewall, autenticação, atualização de sistemas ou segmentação.

Pergunta: Posso bloquear ICMPv6 inteiro? Resposta: Não é recomendável. ICMPv6 participa de funções necessárias, como descoberta de vizinhos e Path MTU Discovery; configure regras específicas.

Pergunta: Como verifico a configuração de rede no Windows? Resposta: Use `ipconfig /all` para interfaces e parâmetros, `route print` para rotas e `nslookup` para consultar DNS.

Pergunta: Como verifico a configuração de rede no Linux? Resposta: Use `ip address` para endereços, `ip route` para rotas, `dig` para DNS e `ss -lntup` para sockets locais.
