"""Ajuda à revisão das anotações de IE com o guia congelado (F8).

É só uma pesquisa de palavras, como um Ctrl+F: não usa o extrator nem sugere etiquetas.
Para cada decisão do guia que se reconhece por palavras, lista as passagens onde essas
palavras aparecem e as etiquetas que o próprio anotador lhes deu. Uma passagem na lista
não quer dizer que esteja errada: quem decide é o anotador, com o guia.

    python -m src.extracao.revisao_ie data/interim/anotacao/ie_avaliacao_anotado.jsonl

Escreve revisao_<ficheiro>.md na mesma pasta, que tem de estar em data/interim/ (fora do
git, porque tem texto dos resumos). No terminal só aparecem contagens.
"""
import json
import re
import sys
from pathlib import Path

MAIUSC = r"[A-ZÀ-ÖØ-Ý]"
NOME = MAIUSC + r"[\w-]+"
# Algarismos que não são anos nem percentagens.
ALGARISMOS = r"(?<![\w.,])(?!(?:19|20)\d\d\b)\d+(?:[ .]\d{3})*(?:,\d+)?(?!\s*%)(?![\w.,]?\d)"
EXTENSO = (r"dois|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|catorze|quinze|"
           r"dezasseis|dezassete|dezoito|dezanove|vinte|trinta|quarenta|cinquenta|sessenta|"
           r"setenta|oitenta|noventa|cem|cento|duzentos|duzentas|trezentos|trezentas|mil")
NUMERO = rf"(?:{ALGARISMOS}|\b(?:{EXTENSO})\b)"
SOFTWARE = (r"SPSS|NVivo|MAXQDA|webQDA|ATLAS\.ti|MATLAB|Matlab|Simulink|Excel|Python|Stata|"
            r"EViews|AMOS|LISREL|Mplus|SmartPLS|ANSYS|Abaqus|COMSOL|SolidWorks|AutoCAD|Revit|"
            r"ArcGIS|QGIS|LabVIEW|OpenFOAM|Fluent|ImageJ|GraphPad|Minitab|JASP|jamovi|SAS|Unity|"
            r"Java|Weka|KNIME|RapidMiner|TensorFlow|Keras|PyTorch|MySQL|Power BI|Tableau|Moodle")

# (secção, padrão, flags). Primeiro as decisões 11–15, que são as mais recentes.
PESQUISAS = [
    ("Decisões 5 e 11: números (contam-se as pessoas; os grupos só quando são a única contagem)",
     NUMERO + r"(?:\s+[\w-]+){1,4}", re.I),
    ("Decisão 12: questionário (METODO como forma de recolha e no desenvolvimento; não como "
     "objeto concreto)", r"\bquestion[áa]rios?\b|\binquéritos?\b", re.I),
    ("Decisão 13: nomes coordenados (um só span)",
     rf"\b{NOME}(?:\s+{NOME})*\s+d[eoa]s?\s+{NOME}(?:\s+{NOME})*"
     rf"(?:\s*,\s*(?:d[eoa]s?\s+)?{NOME})*\s+e\s+(?:d[eoa]s?\s+)?{NOME}", 0),
    ("Decisão 14: município / concelho (ORG se é a instituição; LOC, só o nome, se é o território)",
     r"\bmunic[íi]pios?\b|\bconcelhos?\b|\bc[âa]maras?\s+municipa(?:l|is)\b|\bautarquias?\b|"
     r"\bfreguesias?\b", re.I),
    ("Decisão 15: casos (METODO, sem o número)",
     r"\b(?:estudos?|an[áa]lises?)\s+(?:d[eoa]s?\s+)?(?:[\w-]+\s+){0,2}?casos?\b|"
     r"\bcasos?\s+(?:de\s+estudo|concretos?|pr[áa]ticos?|reais|m[úu]ltiplos?)\b|\bmulticasos?\b", re.I),
    ("Decisão 1: Universidade do Minho (é ORG)", r"\bUniversidade\s+do\s+Minho\b|\bU\.?\s?Minho\b", 0),
    ("Decisão 2: programas e projetos (não são ORG)",
     rf"\bErasmus\+?|\bHorizon(?:te)?\b(?:\s+(?:\d{{4}}|Europa|Europe))?|\bInterreg\b|\bPrograma\s+{NOME}|\bProje(?:c)?to\s+{NOME}", 0),
    ("Decisão 3: software (não é METODO)", rf"\b(?:{SOFTWARE})\b|\bsoftwares?\b", 0),
    ("Decisão 6: escalas e instrumentos com nome próprio (não são METODO)",
     r"\bescalas?\b|\binvent[áa]rios?\b|\bScale\b|\bInventory\b|\bQuestionnaire\b", re.I),
    ("Decisão 7 e regra 5: siglas entre parênteses (a sigla conta como outra entidade)",
     r"\([A-Z][A-Za-z0-9&-]*[A-Z][A-Za-z0-9&-]*\)", 0),
]
MARGEM = 80


def com_etiquetas(texto, labels, a, b):
    """Devolve o trecho texto[a:b] com as etiquetas do anotador marcadas como ⟦…⟧TIPO.
    Usada pelo passagem, para mostrar cada ocorrência no relatório de revisão."""
    partes, pos = [], a
    for i, f, t in sorted(labels):
        if i >= a and f <= b and i >= pos:
            partes += [texto[pos:i], f"⟦{texto[i:f]}⟧{t}"]
            pos = f
    partes.append(texto[pos:b])
    return re.sub(r"\s+", " ", "".join(partes)).strip()


def passagem(texto, labels, s, e):
    """Devolve a passagem à volta de uma ocorrência (MARGEM caracteres de cada lado), alargada para não cortar uma
    etiqueta ao meio, com as etiquetas marcadas. Usada pelo main(), para cada palavra encontrada."""
    a, b = max(0, s - MARGEM), min(len(texto), e + MARGEM)
    # Alarga a janela para não cortar uma etiqueta ao meio.
    for i, f, _ in labels:
        if i < a < f:
            a = i
        if i < b < f:
            b = f
    return ("…" if a > 0 else "") + com_etiquetas(texto, labels, a, b) + ("…" if b < len(texto) else "")


def main(entrada):
    """Ponto de entrada (python -m src.extracao.revisao_ie <ficheiro.jsonl>): procura no ficheiro anotado as
    palavras ligadas às decisões do guia e escreve um relatório para o anotador rever (em data/interim/).
    É só uma pesquisa de palavras: não usa o extrator nem sugere etiquetas."""
    entrada = Path(entrada).resolve()
    interim = (Path(__file__).resolve().parents[2] / "data" / "interim").resolve()
    assert interim in entrada.parents, "o ficheiro tem de estar em data/interim/ (tem texto dos resumos)"
    docs = [json.loads(l) for l in entrada.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = {d["doc_id"] for d in docs}
    anot = Path(__file__).resolve().parents[2] / "annotations"
    conjuntos = {n: set((anot / f"ie_{n}_ids.txt").read_text(encoding="utf-8").split())
                 for n in ("avaliacao", "concordancia")}
    assert len(ids) == len(docs) and ids in conjuntos.values(), "não são os 100 nem os 30"

    linhas = ["# Revisão das anotações com o guia congelado", "",
              f"Ficheiro: `{entrada.name}` ({len(docs)} documentos). Gerado por `src/extracao/revisao_ie.py`.", "",
              "É só uma pesquisa de palavras: não usa o extrator nem sugere etiquetas. Uma passagem "
              "aqui **não quer dizer que esteja errada**. Decide com o guia "
              "(`annotations/guia_anotacao.md`, decisões no fim).", "",
              "- `doc N` é o número do documento na página de anotação.",
              "- `⟦texto⟧TIPO` é uma etiqueta tua; **sem etiqueta** quer dizer que nenhuma etiqueta "
              "toca nas palavras encontradas.", ""]
    contagens = []
    for titulo, padrao, flags in PESQUISAS:
        entradas = []
        for n, d in enumerate(docs, 1):
            texto, labels = d["text"], d["label"]
            for m in re.finditer(padrao, texto, flags):
                s, e = m.span()
                tocam = [t for i, f, t in labels if i < e and s < f]
                marca = ", ".join(sorted(set(tocam))) if tocam else "**sem etiqueta**"
                entradas.append(f"- **doc {n}** · «{m.group(0)}» · {marca}  \n"
                                f"  {passagem(texto, labels, s, e)}")
        contagens.append((titulo.split(":")[0], len(entradas)))
        linhas += [f"## {titulo}", "", f"{len(entradas)} passagens.", ""] + entradas + [""]

    saida = entrada.with_name(f"revisao_{entrada.stem}.md")
    saida.write_text("\n".join(linhas), encoding="utf-8")
    for nome, k in contagens:
        print(f"{nome}: {k} passagens")
    print(f"Escrito: {saida}")


if __name__ == "__main__":
    main(sys.argv[1])
