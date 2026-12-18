# Fundamentos de infraestrutura de redes

Uma rede encaminha dados entre dispositivos por enlaces e protocolos. Uma explicação de rede deve distinguir o que ocorre no enlace local, na camada IP, no transporte e na aplicação.

Ethernet encaminha quadros no enlace local usando endereços MAC. Um switch aprende quais endereços estao associados a cada porta e encaminha quadros conforme sua tabela; broadcast permanece dentro do domínio de camada 2.

Uma VLAN separa logicamente dominios de broadcast em uma infraestrutura compartilhada. Portas access ligam um equipamento a uma VLAN; enlaces trunk transportam varias VLANs com identificação padronizada.

IPv4 identifica interfaces com 32 bits. Um prefixo CIDR como `192.168.10.64/26` representa uma rede de 64 endereços, de `.64` a `.127`; na sub-rede tradicional, `.64` e o endereço de rede, `.127` o broadcast e `.65` a `.126` os endereços de host.

O prefixo indica quantos bits iniciais pertencem a rede. Para IPv4, o total de endereços e `2^(32-prefixo)`; subtrair dois para contar hosts usuais so se aplica a sub-redes tradicionais que reservam endereço de rede e broadcast, não a todos os casos especiais.

IPv6 usa endereços de 128 bits e representação hexadecimal separada por dois-pontos. Zeros contíguos podem ser comprimidos uma vez com `::`; endereços link-local comecam em `fe80::/10` e sao usados no enlace local.

Um prefixo IPv6 identifica uma faixa. `/64` e comum em redes locais, mas a alocação depende do desenho e da política do provedor. Planeje e agregue prefixos por localidade, servico e zona de falha.

O Neighbor Discovery Protocol (NDP) do IPv6 realiza funções de descoberta de vizinhos e roteadores no enlace, substituindo papeis que em IPv4 incluem ARP e mensagens ICMP de configuração. Não bloqueie todo ICMPv6: ele e necessário para operação como descoberta de vizinhos e Path MTU Discovery.

DHCP pode entregar endereços e parametros como gateway e servidores DNS. Em IPv6, endereços tambem podem ser configurados por SLAAC; DHCPv6 pode complementar ou administrar configurações conforme a política da rede.

DNS associa nomes a registros como A para IPv4, AAAA para IPv6 e MX para correio. Resolvedores recursivos consultam a hierarquia e armazenam respostas pelo tempo definido no TTL; servidores autoritativos publicam os dados de uma zona.

Roteadores encaminham pacotes entre redes com base em prefixos e métricas. A rota padrão e usada quando não ha rota mais específica. Um host normalmente envia tráfego fora da sub-rede ao gateway configurado.

NAT traduz endereços entre dominios de rede; NAT44 e comum em redes IPv4, mas não substitui firewall, autenticação nem segmentacao. IPv6 normalmente permite endereçamento global, e controles de acesso continuam necessarios.

Pergunta: o que muda quando um destino esta fora da sub-rede local? Resposta: o host envia o pacote ao gateway padrão, que consulta sua tabela de rotas para escolher o proximo salto.

Pergunta: posso bloquear ICMPv6 para deixar uma rede mais segura? Resposta: bloquear todo ICMPv6 pode quebrar descoberta de vizinhos e diagnóstico de MTU. Defina regras específicas para tipos e direcoes necessarios.
