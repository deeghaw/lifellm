"""Gera corpus curricular em portugues para os dominios semantica e matematica.
Saida deterministica (seed fixa) em data/curriculum/<dominio>/gerado/ — pasta
ignorada pelo git; regenere com: python tools/generate_curriculum.py
"""
from __future__ import annotations
import random
from pathlib import Path

random.seed(20261218)
ROOT=Path("data/curriculum")

# ---------- SEMANTICA ----------

SINONIMOS=[
    ("feliz","alegre","contente","satisfeito"),("triste","abatido","melancólico","deprimido"),
    ("grande","enorme","imenso","vasto"),("pequeno","minusculo","diminuto","miúdo"),
    ("rapido","veloz","ligeiro","prestes"),("devagar","lentamente","pausado","calmo"),
    ("bonito","lindo","formoso","belo"),("feio","horrível","terrível","medonho"),
    ("inteligente","esperto","astuto","perspicaz"),("burro","idiota","tolo","estúpido"),
    ("corajoso","valente","bravo","audaz"),("covarde","medroso","apavorado","timido"),
    ("rico","abastado","endinheirado","afortunado"),("pobre","necessitado","indigente","carente"),
    ("começar","iniciar","comecar","principiar"),("terminar","acabar","concluir","finalizar"),
    ("comprar","adquirir","obter","procurar"),("vender","alienar","negociar","desfazer-se"),
    ("casa","lar","moradia","domicílio"),("carro","automóvel","veículo","automovel"),
    ("amigo","companheiro","colega","parceiro"),("inimigo","adversário","opositor","rival"),
    ("falar","dizer","conversar","comunicar"),("ouvir","escutar","atender","prestar atenção"),
    ("ver","olhar","enxergar","observar"),("comer","ingerir","consumir","alimentar-se"),
    ("beber","tomar","ingerir","saborear"),("dormir","repousar","descansar","pernoitar"),
    ("andar","caminhar","perambular","passear"),("correr","galopar","disparar","precipitar-se"),
    ("frio","gelado","glacial","gélido"),("quente","abrasador","cálido","tórrido"),
    ("limpo","asseado","impecável","higiênico"),("sujo","imundo","encardido","repugnante"),
    ("novo","recente","moderno","inédito"),("velho","antigo","idoso","arcaico"),
    ("forte","poderoso","robusto","vigoroso"),("fraco","débil","frágil","tênue"),
    ("fácil","simples","tranquilo","descomplicado"),("difícil","árduo","complicado","penoso"),
    ("cheio","repleto","lotado","abarrotado"),("vazio","oco","deserto","desocupado"),
    ("alto","elevado","imponente","esguio"),("baixo","rasteiro","reles","humilde"),
    ("largo","amplo","espaçoso","extenso"),("estreito","apertado","justo","limitado"),
    ("doce","açucarado","melado","agradável"),("amargo","acre","azedo","desagradável"),
    ("brilhar","cintilar","reluzir","resplandecer"),("apagar","extinguir","esmaecer","fenecer"),
]

ANTONIMOS=[
    ("alto","baixo"),("grande","pequeno"),("forte","fraco"),("novo","velho"),("bom","mau"),
    ("feliz","triste"),("rico","pobre"),("limpo","sujo"),("cheio","vazio"),("aberto","fechado"),
    ("claro","escuro"),("doce","amargo"),("duro","mole"),("pesado","leve"),("largo","estreito"),
    ("longe","perto"),("cima","baixo"),("dia","noite"),("verão","inverno"),("entrar","sair"),
    ("acender","apagar"),("começar","terminar"),("comprar","vender"),("ganhar","perder"),
    ("subir","descer"),("crescer","diminuir"),("acordar","dormir"),("abrir","fechar"),
    ("amar","odiar"),("amar","detestar"),("elogiar","criticar"),("incluir","excluir"),
    ("permitir","proibir"),("aceitar","recusar"),("concordar","discordar"),("unir","separar"),
    ("juntar","espalhar"),("esconder","revelar"),("lembrar","esquecer"),("encontrar","perder"),
]

CATEGORIAS=[
    ("cachorro","animal"),("gato","animal"),("leão","animal"),("tubarão","animal"),("pássaro","animal"),
    ("salmão","animal"),("formiga","animal"),("borboleta","animal"),("cobra","animal"),("elefante","animal"),
    ("roséira","planta"),("samambaia","planta"),("cacto","planta"),("pinheiro","planta"),("orquídea","planta"),
    ("trigo","alimento"),("arroz","alimento"),("feijão","alimento"),("pão","alimento"),("queijo","alimento"),
    ("ferro","metal"),("ouro","metal"),("prata","metal"),("cobre","metal"),("estanho","metal"),
    ("diamante","pedra preciosa"),("rubi","pedra preciosa"),("esmeralda","pedra preciosa"),("safira","pedra preciosa"),
    ("carro","veículo"),("ônibus","veículo"),("bicicleta","veículo"),("aviao","veículo"),("navio","veículo"),
    ("violão","instrumento musical"),("piano","instrumento musical"),("flauta","instrumento musical"),("bateria","instrumento musical"),
    ("poema","obra literária"),("romance","obra literária"),("conto","obra literária"),("soneto","obra literária"),
    ("mesa","móvel"),("cadeira","móvel"),("sofa","móvel"),("armário","móvel"),("cama","móvel"),
    ("caneta","objeto de escrita"),("lápis","objeto de escrita"),("borracha","objeto de escrita"),("marcador","objeto de escrita"),
    ("verão","estação do ano"),("outono","estação do ano"),("inverno","estação do ano"),("primavera","estação do ano"),
    ("segunda-feira","dia da semana"),("quarta-feira","dia da semana"),("sexta-feira","dia da semana"),("domingo","dia da semana"),
    ("janeiro","mês do ano"),("março","mês do ano"),("julho","mês do ano"),("dezembro","mês do ano"),
    ("paris","capital"),("tóquio","capital"),("cairo","capital"),("lisboa","capital"),("brasília","capital"),
    ("python","linguagem de programação"),("java","linguagem de programação"),("rust","linguagem de programação"),("javascript","linguagem de programação"),
    ("sol","astro"),("lua","astro"),("marte","astro"),("vênus","astro"),("júpiter","astro"),
]

ANALOGIAS=[
    ("ave","ninho","peixe","aquário"),("cachorro","coleira","gato","garrida"),
    ("médico","hospital","professor","escola"),("piloto","aviao","motorista","carro"),
    ("pincel","pintura","caneta","texto"),("martelo","prego","chave de fenda","parafuso"),
    ("livro","leitura","filme","exibição"),("receita","cozinha","manual","montagem"),
    ("semente","árvore","ovo","pinto"),("larva","borboleta","girino","sapo"),
    ("dedo","mão","dedão","pé"),("braço","ombro","perna","quadril"),
    ("pão","padaria","carne","açougue"),("remédio","farmácia","gasolina","posto de combustível"),
    ("escola","aluno","hospital","paciente"),("tribunal","juiz","estádio","jogador"),
    ("raiz","árvore","fundação","prédio"),("título","capítulo","movimento","sinfonia"),
    ("poeta","poema","pintor","quadro"),("compositor","música","escritor","romance"),
    ("termômetro","temperatura","balança","peso"),("bússola","direção","relógio","horas"),
]

SUBSTANTIVOS=["cão","gato","pássaro","flor","livro","carro","casa","rio","montanha","estrela",
              "piano","mesa","janela","ponte","estrada","jardim","mercado","escola","teatro","museu"]
ADJETIVOS=["azul","vermelho","verde","amarelo","grande","pequeno","alto","rápido","feliz","antigo"]
CORES=["azul","vermelho","verde","amarelo","roxo","laranja","rosa","marrom","preto","branco","cinza","dourado"]
LUGARES=["Lisboa","Porto","Coimbra","Braga","Paris","Londres","Madri","Roma","Berlim","Tóquio","Nova York","Rio de Janeiro","São Paulo","Salvador","Recife"]
PROFISSOES=["médico","engenheiro","professor","advogado","arquiteto","enfermeiro","cientista","escritor","músico","artista","cozinheiro","jornalista","programador","dentista","farmacêutico"]


def sem_sinonimos(n):
    out=[]
    grupos=SINONIMOS[:]
    while len(out)<n:
        g=random.choice(grupos); w=random.choice(g[1:])
        out.append(f"'{g[0]}' e '{w}' são sinônimos: significam aproximadamente a mesma coisa.")
    return out

def sem_antonimos(n):
    return [f"'{a}' é o antônimo de '{b}': têm significados opostos." for a,b in
            (random.choice(ANTONIMOS) for _ in range(n))]

def sem_categorias(n):
    out=[]
    for _ in range(n):
        m,c=random.choice(CATEGORIAS)
        out.append(f"Um '{m}' é um tipo de '{c}': pertence à categoria {c}.")
        out.append(f"Nem todo '{c}' é um '{m}': a relação é de tipo e categoria, não de equivalência.")
    return out

def sem_analogias(n):
    out=[]
    for _ in range(n):
        a,b,c,d=random.choice(ANALOGIAS)
        out.append(f"Assim como '{a}' se relaciona com '{b}', '{c}' se relaciona com '{d}'. A analogia é: {a} está para {b} assim como {c} está para {d}.")
    return out

def sem_definicoes(n):
    out=[]
    for _ in range(n):
        s=random.choice(SUBSTANTIVOS); adj=random.choice(ADJETIVOS)
        out.append(f"Um '{s}' {adj} é um '{s}' que apresenta a característica '{adj}'.")
        out.append(f"A palavra '{adj}' qualifica '{s}': descreve uma propriedade ou estado.")
    for _ in range(n//4):
        p=random.choice(PROFISSOES); l=random.choice(LUGARES)
        out.append(f"Um '{p}' trabalha com '{p.replace('or','').replace('a','')}': a profissão de {p} é exercida em {l} e em outros lugares.")
    return out

def sem_hiperonimos(n):
    out=[]
    for _ in range(n):
        m,c=random.choice(CATEGORIAS)
        out.append(f"'{m.capitalize()}' pertence ao grupo dos {c}: seu hiperônimo (categoria mais geral) é '{c}'.")
        out.append(f"'{c.capitalize()}' é mais geral que '{m}': todo '{m}' é '{c}', mas nem todo '{c}' é '{m}'.")
    return out

# ---------- MATEMATICA ----------

def mat_operacoes(n):
    out=[]
    for _ in range(n):
        op=random.choice(["+","-","*","/"])
        if op=="+": a,b=random.randint(11,999),random.randint(11,999); out.append(f"{a} + {b} = {a+b}.")
        elif op=="-":
            a,b=random.randint(11,999),random.randint(11,999)
            if b>a: a,b=b,a
            out.append(f"{a} - {b} = {a-b}.")
        elif op=="*": a,b=random.randint(3,25),random.randint(3,25); out.append(f"{a} × {b} = {a*b}.")
        else:
            b=random.randint(2,12); r=random.randint(2,30); a=b*r
            out.append(f"{a} ÷ {b} = {r}.")
    return out

def mat_tabuada(n):
    out=[]
    for _ in range(n):
        a=random.randint(2,12); b=random.randint(2,12)
        out.append(f"{a} × {b} = {a*b}.")
        if random.random()<0.3: out.append(f"{a*b} ÷ {a} = {b}.")
    return out

def mat_problemas(n):
    SUBJ=["Ana","Bruno","Carla","Diego","Elisa","Fabio","Gabi","Hugo","Iara","Jonas","Karen","Leo","Marta","Nilo","Otávia","Paulo","Queila","Rui","Sara","Tomás"]
    OBJ=["maçãs","livros","canetas","bolas","carros","florins","pedras","conchas","figurinhas","bilhetes","lápis","sucos"]
    out=[]
    for _ in range(n):
        a,b=random.randint(3,60),random.randint(2,30); s=random.choice(SUBJ); o=random.choice(OBJ)
        t=random.random()
        if t<0.3: r=a+b; out.append(f"{s} tinha {a} {o} e comprou mais {b}. No total, {s} ficou com {r} {o}.")
        elif t<0.55:
            if b>a: a,b=b,a
            r=a-b; out.append(f"{s} tinha {a} {o} e deu {b} para um amigo. Restaram {r} {o} com {s}.")
        elif t<0.8: r=a*b; out.append(f"Cada caixa tem {b} {o}. Com {a} caixas, há {r} {o} no total.")
        else:
            b2=random.randint(2,9); r=a*b2; out.append(f"{s} lê {b2} páginas por dia. Em {a} dias, {s} lê {r} páginas.")
    return out

def mat_fracoes(n):
    out=[]
    for _ in range(n):
        d=random.choice([2,3,4,5,6,8,10]); n1=random.randint(1,d-1)
        out.append(f"1/{d} de {d*random.randint(2,9)} é {n1 if n1==1 else n1}.")
        out[-1]=f"{n1}/{d} = {round(n1/d,4)} (fração equivalente em decimal)."
        den=random.randint(2,12); quo=den*random.randint(2,9)
        out.append(f"{quo} ÷ {den} = {quo//den}.")
        out.append(f"Metade de {random.randint(10,200)} é {random.randint(5,100)}.")
    return out

def mat_porcentagem(n):
    out=[]
    for _ in range(n):
        base=random.choice([50,100,200,250,400,500,800,1000]); pct=random.choice([10,20,25,50,75])
        out.append(f"{pct}% de {base} é {base*pct//100}.")
        out.append(f"{base*pct//100} é {pct}% de {base}.")
        a=random.randint(5,50); b=random.randint(5,50)
        out.append(f"A razão entre {a} e {b} é {round(a/b,4)}.")
    return out

def mat_sequencias(n):
    out=[]
    for _ in range(n):
        a0=random.randint(1,20); r=random.randint(2,9); k=random.randint(4,8)
        seq=[a0+i*r for i in range(k)]
        out.append(f"Na progressão {seq[0]}, {seq[1]}, {seq[2]}, ..., o próximo termo é {seq[3]}: a razão é {r}.")
        out.append(f"Progressão aritmética de razão {r}: {a0}, {a0+r}, {a0+2*r}, ... próximo = {a0+3*r}.")
    return out

def mat_comparacao(n):
    out=[]
    for _ in range(n):
        a,b=random.randint(1,9999),random.randint(1,9999)
        if a==b: b+=1
        out.append(f"{a} {'>' if a>b else '<'} {b}: {'maior' if a>b else 'menor'} que.")
        out.append(f"O dobro de {a} é {2*a}; o triplo de {b} é {3*b}; {2*a} {'>' if 2*a>3*b else '<'} {3*b}.")
        out.append(f"A soma dos algarismos de {a} é {sum(int(d) for d in str(a))}.")
    return out

# ---------- LINGUAGEM ----------

CORES_L=["vermelho","azul","verde","amarelo","roxo","laranja","rosa","marrom","preto","branco"]
ANIMAIS=["gato","cachorro","pássaro","peixe","coelho","cavalo","vaca","porco","galinha","ovelha"]
OBJETOS=["livro","caderno","caneta","lápis","mesa","cadeira","porta","janela","copo","prato"]
NUM_POR_EXT=["um","dois","três","quatro","cinco","seis","sete","oito","nove","dez"]
SAUDACOES=[("Bom dia","Bom dia! Como você está?","Estou bem, obrigado."),
           ("Boa tarde","Boa tarde! Tudo bem?","Tudo bem, e você?"),
           ("Boa noite","Boa noite! Como foi seu dia?","Foi bom, obrigado por perguntar."),
           ("Olá","Olá! Qual é o seu nome?","Meu nome é... e o seu?"),
           ("Tudo bem?","Tudo bem, obrigado. E você?","Tudo bem também, obrigado.")]


def lin_frases(n):
    out=[]
    for _ in range(n):
        a=random.choice(ANIMAIS); o=random.choice(OBJETOS); c=random.choice(CORES_L); num=random.choice(NUM_POR_EXT)
        t=random.random()
        if t<0.25: out.append(f"O {a} bebe água e come ração todos os dias.")
        elif t<0.5: out.append(f"A {o} {c} está sobre a mesa da cozinha.")
        elif t<0.75: out.append(f"Eu tenho {num} {o} {'no' if o in ('livro','caderno') else 'na'} mochila.")
        else: out.append(f"O céu está {c} e as nuvens são brancas.")
    return out

def lin_perguntas(n):
    out=[]
    for _ in range(n):
        a=random.choice(ANIMAIS); o=random.choice(OBJETOS); c=random.choice(CORES_L)
        out.append(f"Qual é a cor do céu? O céu é {c}.")
        out.append(f"O que o {a} come? O {a} come ração e bebe água.")
        out.append(f"Onde está a {o}? A {o} está na mochila.")
        out.append(f"Quantos dias tem uma semana? Uma semana tem sete dias.")
        out.append(f"Como você está? Estou bem, obrigado.")
    return out

def lin_dialogo(n):
    out=[]
    for _ in range(n):
        p,r,a=random.choice(SAUDACOES)
        out.append(f"P: {p}\nR: {r}\nA: {a}")
        out.append(f"Pergunta: Qual é o seu nome? Resposta: Meu nome é... Como posso ajudar?")
        out.append(f"Pergunta: Onde você mora? Resposta: Eu moro em {random.choice(LUGARES)}.")
        out.append(f"Pergunta: Que horas são? Resposta: São {random.randint(1,12)} horas.")
    return out

# ---------- DIALOGO (JSONL) ----------

CAPITAIS=[("Brasil","Brasília"),("Portugal","Lisboa"),("Argentina","Buenos Aires"),("Japão","Tóquio"),("França","Paris"),("Itália","Roma"),("Espanha","Madri"),("Alemanha","Berlim"),("Inglaterra","Londres"),("Egito","Cairo"),("Canadá","Ottawa"),("Austrália","Canberra"),("México","Cidade do México"),("Chile","Santiago"),("Colômbia","Bogotá")]
FATOS_QA=[("Quem escreveu Dom Casmurro?","Dom Casmurro foi escrito por Machado de Assis."),
           ("Qual é o maior planeta do sistema solar?","Júpiter é o maior planeta do sistema solar."),
           ("Em que ano o homem pisou na Lua?","O homem pisou na Lua em 1969."),
           ("Qual é a fórmula da água?","A fórmula da água é H2O."),
           ("Quem foi Tiradentes?","Tiradentes foi um líder da Inconfidência Mineira."),
           ("O que é fotossíntese?","Fotossíntese é o processo pelo qual as plantas produzem alimento usando luz."),
           ("Quem pintou a Mona Lisa?","Leonardo da Vinci pintou a Mona Lisa."),
           ("O que é um algoritmo?","Um algoritmo é uma sequência de passos para resolver um problema."),
           ("Quem descobriu o Brasil?","Pedro Álvares Cabral descobriu o Brasil em 1500."),
           ("O que é um eclipse?","Eclipse é quando um astro bloqueia a luz de outro."),
           ("Qual é a capital da França?","A capital da França é Paris."),
           ("Quantos dias tem uma semana?","Uma semana tem sete dias."),
           ("Qual é o oceano mais profundo?","O oceano Pacífico é o mais profundo."),
           ("O que significa 'saudade'?","Saudade é um sentimento de nostalgia ou falta de alguém."),
           ("Qual é a moeda do Japão?","A moeda do Japão é o iene."),
           ("Quantos estados tem o Brasil?","O Brasil tem 26 estados e o Distrito Federal."),
           ("O que é a gravidade?","Gravidade é a força que atrai os objetos em direção ao centro da Terra."),
           ("Quem foi Albert Einstein?","Albert Einstein foi um físico que formulou a teoria da relatividade."),
           ("O que é o DNA?","DNA é a molécula que carrega a informação genética dos seres vivos.")]

def dia_qa(n):
    import json
    def emit(q,a): return json.dumps({"text":f"Pergunta: {q} Resposta: {a}"},ensure_ascii=False)
    lines=[]
    for _ in range(n):
        t=random.random()
        if t<0.35:
            pais,cap=random.choice(CAPITAIS); lines.append(emit(f"Qual é a capital d{('o' if pais in ('Brasil','Portugal','Egito','México') else 'a')} {pais}?",f"A capital d{('o' if pais in ('Brasil','Portugal','Egito','México') else 'a')} {pais} é {cap}."))
        elif t<0.6:
            a,b=random.randint(2,50),random.randint(2,50); op=random.choice(["+","-"])
            if op=="-" and b>a: a,b=b,a
            r=a+b if op=="+" else a-b
            sym="mais" if op=="+" else "menos"
            lines.append(emit(f"Quanto é {a} {sym} {b}?",f"{a} {sym} {b} é igual a {r}."))
        elif t<0.8:
            q,a=random.choice(FATOS_QA); lines.append(emit(q,a))
        else:
            a=random.choice(ANIMAIS); c=random.choice(CORES_L)
            lines.append(emit(f"O que um {a} come?",f"Um {a} come ração e come {c} quando tem sede de água."))
            lines.append(emit(f"Qual é a cor preferida de um {a}?",f"Não existe cor preferida; o {a} não escolhe cores."))
    return lines

# ---------- CIENCIAS ----------

def cie_fatos(n):
    out=[]
    FATOS=[
        "A fotossíntese é o processo pelo qual as plantas convertem luz solar, água e gás carbônico em glicose e oxigênio.",
        "A água ferve a 100°C ao nível do mar e congela a 0°C.",
        "O corpo humano tem 206 ossos.",
        "O DNA é uma molécula em forma de dupla hélice que carrega a informação genética.",
        "A gravidade é a força que atrai os objetos em direção ao centro da Terra.",
        "O oxigênio é essencial para a respiração celular dos seres humanos.",
        "A luz viaja a aproximadamente 300.000 quilômetros por segundo no vácuo.",
        "Os antibióticos combatem infecções causadas por bactérias, não por vírus.",
        "A tabela periódica organiza os elementos químicos por número atômico.",
        "A célula é a unidade básica da vida.",
        "O coração humano bombeia sangue para todo o corpo através de artérias e veias.",
        "Os ecossistemas são formados por seres vivos e pelo ambiente em que vivem.",
        "A energia não se cria nem se destrói, apenas se transforma (lei da conservação de energia).",
        "O efeito estufa é causado por gases como o CO2 que retêm calor na atmosfera.",
        "As estações do ano ocorrem por causa da inclinação do eixo da Terra.",
        "A Lua orbita a Terra aproximadamente a cada 27 dias.",
        "A Terra é o terceiro planeta a partir do Sol.",
        "A velocidade da luz é maior que a do som: por isso vemos o relâmpago antes de ouvir o trovão.",
        "As plantas liberam oxigênio durante o dia e absorvem gás carbônico.",
        "O sistema solar tem oito planetas: Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, Urano e Netuno.",
        "O calor é transferido por condução, convecção e radiação.",
        "As vacinas treinam o sistema imunológico para reconhecer agentes patogênicos.",
        "A pressão atmosférica diminui com a altitude.",
        "Os elétrons orbitam o núcleo do átomo em níveis de energia.",
        "A fotossíntese ocorre nos cloroplastos das células vegetais.",
        "O som é uma onda mecânica que precisa de um meio material para se propagar.",
        "Os mamíferos são animais vertebrados que produzem leite para seus filhotes.",
        "A evolução das espécies ocorre por seleção natural.",
        "O cérebro humano tem cerca de 86 bilhões de neurônios.",
        "A energia solar é renovável e vem da fusão de hidrogênio no Sol.",
    ]
    while len(out)<n:
        f=random.choice(FATOS)
        out.append(f)
        out.append(f"Em resumo: {f[0].lower()+f[1:]}")
    return out[:n]

def write(domain:str,files:dict[str,list[str]]):
    d=ROOT/domain/"gerado"; d.mkdir(parents=True,exist_ok=True)
    for name,lines in files.items():
        path=d/(name if "." in name else f"{name}.txt")
        path.write_text("\n".join(lines)+"\n",encoding="utf-8")
        print(f"{path}: {len(lines)} linhas")

N=4000
write("semantica",{
    "sinonimos":sem_sinonimos(N),
    "antonimos":sem_antonimos(N),
    "categorias":sem_categorias(N//2),
    "analogias":sem_analogias(N//2),
    "definicoes":sem_definicoes(N//2),
    "hiperonimos":sem_hiperonimos(N//2),
})
write("matematica",{
    "operacoes":mat_operacoes(N),
    "tabuada":mat_tabuada(N),
    "problemas":mat_problemas(N//2),
    "fracoes":mat_fracoes(N//4),
    "porcentagem":mat_porcentagem(N//2),
    "sequencias":mat_sequencias(N//2),
    "comparacao":mat_comparacao(N//2),
})
write("linguagem",{"frases":lin_frases(N//2),"perguntas":lin_perguntas(N//4),"dialogo":lin_dialogo(N//4)})
write("dialogo",{"qa.jsonl":dia_qa(N//4)})
write("ciencias",{"fatos":cie_fatos(N//2)})
print("ok")
