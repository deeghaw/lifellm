"""Gera corpus de raciocinio em portugues: aritmetica contextual, silogismos,
analogias semanticas, negacao e ordenacao. Saida deterministica (seed fixa).
"""
from __future__ import annotations
import json, random
from pathlib import Path

random.seed(20261217)
OUT=Path("data/curriculum/raciocinio")
OUT.mkdir(parents=True,exist_ok=True)

NUM_EXT={0:"zero",1:"um",2:"dois",3:"três",4:"quatro",5:"cinco",6:"seis",7:"sete",8:"oito",9:"nove",10:"dez",11:"onze",12:"doze",13:"treze",14:"catorze",15:"quinze",16:"dezesseis",17:"dezessete",18:"dezoito",19:"dezenove",20:"vinte"}
OBJ=["maçãs","livros","canetas","bolas","carros","florins","pedras","conchas","figurinhas","bilhetes"]
SUBJ=["Ana","Bruno","Carla","Diego","Elisa","Fabio","Gabi","Hugo","Iara","Jonas","Karen","Leo","Marta","Nilo","Otávia","Paulo","Queila","Rui","Sara","Tomás"]

def num(n:int)->str: return NUM_EXT.get(n,str(n))

def aritmetica(n:int)->list[str]:
    out=[]
    for _ in range(n):
        a,b=random.randint(2,20),random.randint(2,15)
        op=random.choice(["+","-","*"])
        if op=="+": r=a+b; frase=f"{random.choice(SUBJ)} tinha {num(a)} {random.choice(OBJ)} e ganhou mais {num(b)}. Quantos objetos ela tem agora? {num(a)} mais {num(b)} é igual a {num(r)}."
        elif op=="-":
            if b>a: a,b=b,a
            r=a-b; frase=f"{random.choice(SUBJ)} tinha {num(a)} {random.choice(OBJ)} e deu {num(b)} para um amigo. Quantos objetos restaram? {num(a)} menos {num(b)} é igual a {num(r)}."
        else:
            b=random.randint(2,9); r=a*b; frase=f"Cada caixa tem {num(b)} {random.choice(OBJ)}. Se há {num(a)} caixas, quantos objetos há no total? {num(a)} vezes {num(b)} é igual a {num(r)}."
        out.append(frase)
    return out

def silogismos(n:int)->list[str]:
    cats=[("gatos","animais"),("cães","animais"),("roseiras","plantas"),("pinheiros","plantas"),("salmões","peixes"),("eagles","aves"),("trigo","alimentos"),("ferro","metais"),("diamantes","pedras preciosas"),("poemas","textos")]
    beings=["Felix","Rex","Mia","Thor","Luna","Bob","Nina","Zeca","Pitu","Amora"]
    out=[]
    for _ in range(n):
        c1,c2=random.choice(cats); b=random.choice(beings)
        out.append(f"Todos os {c1} são {c2}. {b} é um {c1[:-1] if c1.endswith('s') else c1}. Portanto, {b} é um {c2[:-1] if c2.endswith('s') else c2}.")
        neg=random.choice(cats)
        out.append(f"Nem todo {neg[0][:-1] if neg[0].endswith('s') else neg[0]} é {neg[1]}. Alguns podem não ser. Isso significa que não se pode afirmar que todos pertencem a essa categoria.")
    return out

ANALOGIAS=[
    ("rei","rainha","homem","mulher"),("pai","mãe","filho","filha"),("dia","noite","claro","escuro"),
    ("cão","latido","gato","miado"),("ave","ninho","abelha","colmeia"),("livro","ler","música","ouvir"),
    ("medicina","cura","alimento","nutri"),("chave","porta","senha","conta"),("professor","ensina","médico","trata"),
    ("verão","calor","inverno","frio"),("semente","planta","ovo","pintinho"),("fogo","calor","gelo","frio"),
]
def analogias(n:int)->list[str]:
    out=[]
    for _ in range(n):
        a,b,c,d=random.choice(ANALOGIAS)
        out.append(f"Assim como {a} se relaciona com {b}, {c} se relaciona com {d}. A analogia é: {a} está para {b} assim como {c} está para {d}.")
    return out

def semantica(n:int)->list[str]:
    pares=[("feliz","alegre"),("triste","melancólico"),("grande","enorme"),("pequeno","minúsculo"),("rápido"," veloz".strip()),("lento","devagar"),("bonito","formoso"),("feio","horrível"),("começar","iniciar"),("terminar","concluir"),("falar","dizer"),("ouvir","escutar")]
    hip=[("cão","animal"),("roseira","planta"),("sal","condimento"),("violino","instrumento"),("martelo","ferramenta"),("poesia","texto"),("tigre","felino"),("trigo","cereal")]
    out=[]
    for _ in range(n):
        a,b=random.choice(pares)
        out.append(f"{a.capitalize()} e {b} têm significado semelhante: são sinônimos. {a.capitalize()} significa o mesmo que {b}.")
        c,d=random.choice(hip)
        out.append(f"{c.capitalize()} é um tipo de {d}: {c} pertence à categoria {d}.")
        out.append(f"Se algo é um {d}, pode ser um {c}, mas nem todo {d} é {c}. A relação é de tipo e categoria.")
    return out

def negacao_logica(n:int)->list[str]:
    props=["chove","faz sol","o banco está aberto","a loja tem desconto","o ônibus atrasou","o exame foi aprovado","o time ganhou","a comida esfriou"]
    out=[]
    for _ in range(n):
        p=random.choice(props)
        out.append(f"Não é verdade que {p}. Portanto, o contrário de '{p}' é que {p.replace('o ','a ',1) if p.startswith(('o ','a ')) else 'não '+p}.")
        q=random.choice(props)
        out.append(f"Se {p} e também {q}, as duas coisas aconteceram juntas. A conjunção 'e' exige que ambas sejam verdadeiras.")
        out.append(f"{p.capitalize()} ou {q}: pelo menos uma das duas é verdadeira, mas pode ser apenas uma delas.")
    return out

def ordenacao(n:int)->list[str]:
    itens=["maçã","pera","uva","kiwi","manga","banana","laranja","melancia","abacaxi","pêssego"]
    out=[]
    for _ in range(n):
        seq=random.sample(itens,4)
        pos=seq.index(random.choice(seq))
        out.append(f"Na fila estão {seq[0]}, depois {seq[1]}, em seguida {seq[2]} e por último {seq[3]}. Quem está na posição {pos+1}? {seq[pos].capitalize()}.")
        taller=random.sample(["Ana","Bia","Caio","Duda","Elô","Fê","Gui","Helo"],3)
        out.append(f"{taller[0]} é mais alta que {taller[1]}, e {taller[1]} é mais alta que {taller[2]}. A mais alta é {taller[0]} e a mais baixa é {taller[2]}.")
    return out

def main(total:int=6000):
    linhas=[]
    geradores=[aritmetica,silogismos,analogias,semantica,negacao_logica,ordenacao]
    por=len(geradores)
    for g in geradores: linhas.extend(g(total//por))
    random.shuffle(linhas)
    path=OUT/"raciocinio.txt"
    path.write_text("\n\n".join(linhas),encoding="utf-8")
    print(f"{len(linhas)} exemplos -> {path}")

if __name__=="__main__": main()
