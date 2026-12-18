# Operacao, segurança e diagnóstico de redes

Projete a rede com menor privilegio: cada usuário, servico e segmento deve receber somente os fluxos necessarios. Documente origem, destino, protocolo, porta, justificativa e responsável por cada regra de firewall.

Separe ambientes e niveis de confiança com VLANs, sub-redes, listas de controle e politicas de firewall. Segmentacao reduz o alcance de uma falha, mas exige rotas, DNS e regras de comunicação bem documentadas.

Mantenha firmware de roteadores, switches, pontos de acesso e servidores atualizado. Troque senhas padrão, desative servicos de administração desnecessarios e restrinja interfaces de gerenciamento a redes administrativas.

Para Wi-Fi, use mecanismos de segurança atuais suportados pelos dispositivos, senhas fortes e firmware atualizado. Separe visitantes e equipamentos IoT dos sistemas administrativos e limite a comunicação entre segmentos conforme a necessidade.

Monitoramento combina disponibilidade, latência, perda de pacotes, uso de enlaces, erros de interface, capacidade, temperatura e estado dos servicos. Alertas devem ter limites acionaveis e um responsável definido.

Centralize logs com horário sincronizado. Proteja o acesso e a retenção dos registros; correlacione eventos de autenticao, firewall, DNS, DHCP, switches e aplicações para reconstruir a linha do tempo de um incidente.

Um procedimento seguro de diagnóstico avanca da camada fisica para a aplicação: energia e enlace, configuração local, gateway, rota, resolucao DNS, conectividade da porta, TLS e resposta da aplicação. Compare com um host conhecido que funciona.

No Windows, `ipconfig /all` mostra interfaces e parametros, `route print` mostra rotas, `nslookup` consulta DNS, `tracert` mostra saltos observados e `Test-NetConnection host -Port 443` verifica conectividade TCP com uma porta.

No Linux, `ip address` mostra interfaces e endereços, `ip route` mostra rotas, `ss -lntup` lista sockets locais, `dig` consulta DNS, `traceroute` investiga saltos e `curl -v --connect-timeout 5 https://host/` mostra etapas de uma requisição HTTPS.

O ping usa ICMP e e util para observar alcance e latência, mas pode ser filtrado. Falha de ping não prova que o host esta desligado; sucesso de ping não prova que uma porta ou aplicação esta saudavel.

Capturas de pacotes com `tcpdump` ou Wireshark ajudam a observar DNS, handshakes, retransmissoes e resets. Colete somente em redes autorizadas, minimize dados pessoais e proteja arquivos de captura, que podem conter informações sensíveis.

Uma mudança de rede deve ter escopo, janela, responsável, plano de validação e rollback. Salve a configuração anterior, altere um componente por vez e monitore o servico após a implementação.

Backups de configurações devem ser criptografados, versionados com controle de acesso e testados em restaurações. Um arquivo de backup que nunca foi restaurado não demonstra que a recuperacao funciona.

Pergunta: DNS resolve e o gateway responde, mas a conexão TCP falha. Qual proximo passo? Resposta: verifique a rota ao destino, a porta e o protocolo, regras de firewall nos dois lados, estado do servico e logs. Teste do host cliente e do servidor para separar caminho de aplicação.

Pergunta: como evitar indisponibilidade ao mudar uma regra de firewall? Resposta: documente a regra e sua justificativa, prepare a configuração anterior, aplique em janela controlada, teste os fluxos autorizados e mantenha um rollback pronto.
