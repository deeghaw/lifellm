# Engenharia de software e manutenção

Controle de versão registra alterações e permite comparar, revisar e recuperar estados do codigo. Commits pequenos devem representar uma mudança coerente e ter uma mensagem que explique a intencao.

Uma revisao de codigo deve procurar erros logicos, casos limite, efeitos colaterais, risco de segurança, custo operacional e falta de observabilidade. Uma diferenca pequena e mais facil de revisar do que uma alteracao extensa sem etapas.

Uma interface pública inclui funções, argumentos, arquivos de configuração e formatos persistidos. Mudancas nessa interface precisam manter compatibilidade ou migrar os dados de modo explicito.

Automatize verificações repetitivas: formatacao, análise estatica, compilacao, testes unitarios e empacotamento. Cada verificacao deve apontar claramente a falha e como reproduzi-la.

Separe configuração de codigo. Valores específicos do ambiente podem vir de argumentos, variáveis de ambiente ou arquivos locais ignorados pelo controle de versão. Credenciais devem ser protegidas e rotacionáveis.

Uma operação idempotente pode ser repetida sem produzir efeitos duplicados. Para tarefas que podem ser reiniciadas, salve cursores após persistir a saída e use identificadores ou hashes para evitar importar o mesmo conteúdo varias vezes.

Para desempenho, meca primeiro. Registre latência, memória, taxa de processamento e operações de entrada e saída; compare a mesma carga antes e depois de uma mudança. Otimize o gargalo medido e confira a qualidade do resultado.

Prefira streaming para arquivos grandes, cache quando os dados podem ser reutilizados e concorrência de I/O quando a tarefa espera pela rede ou pelo disco. Paralelizar trabalho limitado por CPU exige considerar processos, threads, aceleradores e custo de coordenação.

Uma aplicação resiliente define timeout para chamadas externas, limita tentativas, usa espera exponencial com aleatoriedade para evitar tempestades e respeita `Retry-After` quando o servidor pede pausa.

Não registre tokens de acesso, senhas, chaves privadas ou conteúdo pessoal em logs. Registre identificadores de operação e mensagens de erro sanitizadas suficientes para correlacionar eventos.

Documente como instalar, configurar, executar, diagnosticar e recuperar o sistema. Inclua versoes suportadas, formatos de entrada, localizacao dos logs e procedimento de backup.

Pergunta: o que é uma mudança idempotente? Resposta: uma operação que pode ser executada de novo sem repetir efeitos como criar registros duplicados ou pular dados ainda não processados.

Pergunta: como acelerar um programa? Resposta: primeiro meco uma carga representativa, identifico se o limite e CPU, memória, disco ou rede, otimizo esse trecho e comparo desempenho e corretude depois da mudança.
