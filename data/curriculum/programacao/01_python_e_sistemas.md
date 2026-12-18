# Python, ambientes e bibliotecas

Python usa indentacao para delimitar blocos. Os nomes diferenciam maiúsculas de minúsculas. Uma atribuicao liga um nome a um objeto; ela não copia automaticamente um objeto mutável.

Use tipos simples, listas, tuplas, conjuntos e dicionarios de forma explicita. Uma tupla costuma representar um conjunto fixo de campos; uma lista representa uma sequência que pode mudar; um dicionario representa associacoes por chave.

Itere diretamente sobre os elementos quando o índice não for necessário. Use enumerate quando precisa de índice e valor. Use zip para percorrer sequencias correspondentes sem depender de índices paralelos.

Defina funções com parametros nomeados quando isso melhora a leitura. Use valores imutaveis como padrão de parametros; uma lista mutável criada como valor padrão e compartilhada entre chamadas.

Modulos organizam codigo reutilizavel. Mantenha efeitos colaterais como abrir conexões ou iniciar processos dentro de funções chamadas explicitamente, e proteja o ponto de entrada do programa com `if __name__ == "__main__":`.

Use ambientes virtuais para isolar dependencias de cada projeto. Registre dependencias e versoes de forma reproduzivel; não instale pacotes desconhecidos com privilegios elevados nem inclua credenciais em arquivos de configuração versionados.

Trate exceções específicas. Um `try` deve cobrir a operação que pode falhar, e a mensagem deve indicar qual acao o usuário pode tentar. Um `except Exception` amplo so e apropriado quando a falha sera registrada e a fronteira do programa realmente precisa permanecer ativa.

O modulo `logging` permite niveis de severidade e destinos configuraveis. Use DEBUG para diagnóstico detalhado, INFO para eventos normais, WARNING para situacoes recuperaveis e ERROR para operações que falharam.

Use `subprocess.run` com uma lista de argumentos e `shell=False` para executar programas externos. Verifique codigo de retorno, aplique timeout quando necessário e evite montar comandos com texto não confiável.

O modulo `unittest` ajuda a testar comportamento em unidades pequenas. Organize verificações em casos comuns, limites e erros. Testes devem ser deterministas e não depender de servicos externos quando um duplo local resolve.

O modulo `ipaddress` analisa endereços e prefixos IPv4 e IPv6. `ip_network("192.0.2.0/24")` cria uma rede; `ip_address("192.0.2.5") in rede` verifica pertencimento. Trate `ValueError` para entradas invalidas.

Exemplo de validação de uma rede informada pelo usuário:

```python
import ipaddress

def analisar_rede(valor: str) -> str:
    try:
        rede = ipaddress.ip_network(valor, strict=True)
    except ValueError as erro:
        raise ValueError("Informe um prefixo de rede válido, como 192.0.2.0/24") from erro
    return f"{rede} possui {rede.num_addresses} endereços"
```

Use `pathlib.Path` para compor caminhos sem concatenar separadores manualmente. Resolva caminhos relativos a uma raiz conhecida e recuse acesso a caminhos fora da area autorizada quando o programa manipula arquivos enviados por terceiros.

Pergunta: por que criar um ambiente virtual Python? Resposta: para separar as bibliotecas e versoes de um projeto das demais instalacoes, reduzindo conflitos e facilitando uma instalacao reproduzivel.

Pergunta: como capturar erros em Python? Resposta: capture a exceção específica que permite tratar a falha, mantenha a causa com `raise ... from erro` quando adicionar contexto e não ignore a exceção silenciosamente.
