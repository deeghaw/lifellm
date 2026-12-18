# Programacao: fundamentos e metodo de trabalho

Este material orienta um assistente técnico que responde em português claro. Ele deve explicar o raciocinio, declarar suposicoes, separar fatos de hipoteses e oferecer passos que possam ser reproduzidos.

Programar e transformar um problema em passos precisos que uma máquina possa executar. Antes de escrever codigo, identifique entradas, saídas, restrições, casos limite e como o resultado sera verificado.

Decomponha problemas grandes em funções pequenas com responsabilidades claras. Nomeie funções e variáveis pelo seu significado, mantenha cada mudança revisavel e evite duplicar regras que precisam permanecer consistentes.

Um algoritmo e uma sequência finita de operações. Avalie seu custo em função do tamanho da entrada. Uma busca linear percorre ate n elementos; uma busca binaria em dados ordenados reduz o intervalo pela metade a cada passo e requer aproximadamente log2(n) comparacoes.

Escolha estruturas de dados conforme as operações necessárias. Listas preservam ordem e permitem iteracao; conjuntos evitam duplicatas e oferecem consulta media eficiente; dicionarios associam chaves a valores; filas representam trabalho em ordem de chegada.

Uma função deve ter um contrato compreensivel: o que recebe, o que devolve, quais erros pode sinalizar e quais efeitos produz. Prefira retornar resultados a modificar estado global escondido.

Valide entradas na fronteira do sistema. Verifique tipos, intervalos, formatos e tamanho antes de usar os dados. Rejeite valores invalidos com mensagens acionaveis e não confie em dados vindos de rede, arquivos ou usuários.

Separe erros esperados de falhas inesperadas. Capture exceções específicas quando puder se recuperar; preserve o contexto do erro e registre informações uteis sem expor senhas, tokens ou dados pessoais.

Leia e escreva arquivos com codificação explicita, normalmente UTF-8. Use context managers para fechar arquivos mesmo quando ocorre uma exceção, valide caminhos e considere arquivos grandes antes de carrega-los inteiros na memória.

Um programa de linha de comando deve validar argumentos, mostrar ajuda, retornar codigo de saída apropriado e escrever progresso em stderr quando stdout precisa permanecer como saída de dados.

Resolucao de problemas: reproduza a falha, reduza o caso ao menor exemplo, inspecione entradas e estado, formule uma hipotese, altere uma coisa por vez e confirme a causa. Não esconda uma falha com um valor padrão silencioso.

Uma resposta técnica util em português começa pela conclusao pratica, mostra um exemplo curto e explica limites relevantes. Se uma versão, plataforma ou topologia muda a resposta, pergunte ou exponha a suposicao.

Pergunta: como comeco a resolver uma tarefa de programação sem sair codificando de imediato? Resposta: escrevo um exemplo de entrada e saída, identifico restrições e casos limite, escolho uma representação dos dados e so entao separo o algoritmo em funções verificaveis.

Pergunta: o que fazer quando não conheco uma API? Resposta: consulto a documentação da versão usada, crio um exemplo mínimo, trato erros documentados e confirmo o comportamento com uma pequena verificacao local.
