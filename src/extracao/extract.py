"""Extração de informação (fase F8 do PLANO.md): organizações, locais, métodos e tamanho da amostra.

Tipos (definições e casos-limite em annotations/guia_anotacao.md):
- ORG: organizações com nome (empresas, hospitais, autarquias, escolas, associações, …);
- LOC: locais com nome (países, regiões, distritos, concelhos, cidades);
- METODO: métodos de investigação (dicionário METODOS);
- AMOSTRA: dimensão da amostra ('N = 230', '120 participantes').
Nunca devolve pessoas: as entidades PER do spaCy são descartadas.

Técnicas (versão 2 das regras, VERSAO):
- ORG e LOC: NER do spaCy (pt_core_news_lg), com filtros (áreas, instrumentos, gentílicos, siglas
  desconhecidas), uma regra que passa a ORG os "locais" que começam por um nome de instituição
  ('Hospital de Braga') e um dicionário de distritos, regiões e concelhos do Minho;
- METODO: dicionário + PhraseMatcher, siglas de técnicas, sufixos ('-metria') e cabeças com
  modificador ('ensaio monotónico');
- AMOSTRA: expressões regulares;
- os spans alargam-se aos modificadores pela classe gramatical do spaCy, e uma sigla entre parênteses
  ao lado de um nome por extenso conta como outra entidade do mesmo tipo (regra 5 do guia).

Amostras (config.yaml → ie), sorteadas do dev UMA vez, antes de escrever as regras:
- 100 reservados para a avaliação, 30 deles anotados por duas pessoas. Nunca servem para desenvolver
  as regras e são avaliados uma vez, com --avaliar … --final, depois de as congelar;
- 40 para desenvolver as regras.
A IA não anota: este script sorteia, exporta os textos para a ferramenta de anotação,
extrai e avalia. Os textos exportados ficam em data/interim/, fora do git.

Uso (a partir da raiz do repositório):
    python -m src.extracao.extract --amostras          # uma vez: IDs -> annotations/
    python -m src.extracao.extract --exportar          # textos para o doccano -> data/interim/anotacao/
    python -m src.extracao.extract --prototipo         # extrai no dev sem os reservados -> results/ie/
    python -m src.extracao.extract --guardar EXPORT.jsonl NOME       # anotação do doccano -> annotations/ (sem texto)
    python -m src.extracao.extract --desenvolvimento   # P, R e F1 nos 40 de desenvolvimento (para afinar)
    python -m src.extracao.extract --concordancia A.jsonl B.jsonl    # F1 entre os dois anotadores (30 docs)
    python -m src.extracao.extract --folha             # discordâncias A/B para o grupo decidir -> data/interim/
    python -m src.extracao.extract --resolucao FOLHA.md              # decisões do grupo -> annotations/ (sem texto)
    python -m src.extracao.extract --ouro              # annotations/ie_ouro.jsonl (A, B e decisões)
    python -m src.extracao.extract --avaliar OURO.jsonl --final      # P, R e F1 nos 100 reservados
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import yaml
from spacy.matcher import PhraseMatcher

from src.preprocessamento.preprocess import MODELO
from src.dados.split import load_dev

INTERIM = Path("data/interim/anotacao")
OUT = Path("results/ie")

# ----------------------------------------------------------------------------- recursos
# Versão 0 e 1 (22 nov): escritas a ver o dev sem os reservados. Versão 2 (25 nov): afinada nos 40 de
# desenvolvimento anotados (results/ie/desenvolvimento_v*.csv). Na versão 2 só entram regras gerais,
# tiradas do guia ou de famílias de métodos; não entram termos que só aparecem num desses documentos.
# Os 100 reservados nunca se leem.
# A VERSÃO 2 ESTÁ CONGELADA (25 nov): é a que se avalia nos 100 reservados. Mudar uma regra depois
# disso, por causa de algo visto nos 100, invalida a avaliação.
VERSAO = 2
METODOS = [
    "questionário", "questionários", "inquérito", "inquéritos", "inquérito por questionário",
    "inquéritos por questionário", "entrevista", "entrevistas", "entrevista semiestruturada",
    "entrevistas semiestruturadas", "entrevista semi-estruturada", "entrevistas semi-estruturadas",
    "grupo focal", "grupos focais", "focus group", "focus groups", "estudo de caso", "estudos de caso",
    "estudo de casos", "estudo de caso múltiplo", "revisão sistemática", "revisão sistemática da literatura",
    "revisão da literatura", "revisão de literatura", "revisão bibliográfica", "meta-análise",
    "análise de conteúdo", "análise temática", "análise documental", "análise estatística",
    "análise fatorial", "análise fatorial confirmatória", "análise fatorial exploratória",
    "análise de regressão", "regressão linear", "regressão logística", "equações estruturais",
    "modelação de equações estruturais", "modelo de equações estruturais", "anova", "análise de variância",
    "observação participante", "observação direta", "investigação-ação", "etnografia", "estudo etnográfico",
    "grounded theory", "teoria fundamentada", "método delphi", "estudo longitudinal", "estudo transversal",
    "estudo quasi-experimental", "estudo quase-experimental", "estudo experimental", "ensaio clínico",
    "ensaios clínicos", "elementos finitos", "método dos elementos finitos", "simulação numérica",
    "simulações numéricas", "dinâmica de fluidos computacional", "aprendizagem automática",
    "machine learning", "aprendizagem profunda", "deep learning", "rede neuronal", "redes neuronais",
    "redes neuronais artificiais", "análise swot", "six sigma", "design science research", "estudo piloto",
    "métodos mistos", "metodologia mista", "metodologia qualitativa", "metodologia quantitativa",
    "abordagem qualitativa", "abordagem quantitativa", "análise de clusters", "análise de componentes principais",
    "espectroscopia", "cromatografia", "microscopia eletrónica", "difração de raios x",
    # versão 2
    "inquérito por entrevista", "inquéritos por entrevista", "entrevista em profundidade",
    "entrevistas em profundidade", "estudos de casos", "caso de estudo", "casos de estudo", "análise de casos",
    "estudo qualitativo", "estudo quantitativo", "estudo descritivo", "estudo exploratório", "estudo correlacional",
    "estudo comparativo", "estudo observacional", "estudo de coorte", "estudo caso-controlo",
    "pesquisa bibliográfica", "pesquisa documental", "pesquisa qualitativa", "pesquisa quantitativa",
    "pesquisa de campo", "trabalho de campo", "visita de campo", "visitas de campo", "notas de campo",
    "diário de campo", "checklist", "checklists", "lista de verificação", "grelha de observação",
    "grelhas de observação", "bola de neve", "amostragem por conveniência", "amostragem de conveniência",
    "amostragem aleatória", "amostragem estratificada", "scoping review", "revisão de âmbito",
    "revisão integrativa", "revisão narrativa", "action research", "investigação ação", "case study",
    "análise qualitativa", "análise quantitativa", "análise descritiva", "análise multivariada",
    "análise de sensibilidade", "análise do discurso", "análise de discurso", "análise de correspondências",
    "análise de sobrevivência", "teste t", "qui-quadrado", "regressão", "logit", "probit", "modelo logit",
    "modelos logit", "modelo probit", "modelo econométrico", "modelos econométricos", "dados em painel",
    "algoritmo genético", "algoritmos genéticos", "algoritmos evolucionários", "computação evolucionária",
    "simulação computacional", "simulação discreta", "simulação de eventos discretos", "método de monte carlo",
    "simulação de monte carlo", "ressonância magnética nuclear", "eletroforese", "microscópio eletrónico",
    "microscopia confocal", "difração de raios-x",
]
# Siglas de técnicas, comparadas com maiúsculas ('SEM' sim, 'sem' não).
SIGLAS_METODO = {"RMN", "NMR", "SEM", "TEM", "MEV", "EDS", "EDX", "XRD", "DRX", "FTIR", "ATR-FTIR", "XPS", "DSC",
                 "TGA", "AFM", "HPLC", "GC-MS", "LC-MS", "CLSM", "UV-Vis", "PCA", "ANOVA", "MANOVA", "AFC", "AFE",
                 "PLS", "PLS-SEM", "CFD", "FEM", "SWOT"}
# Palavras que só são método com um modificador: 'ensaio monotónico' sim; 'este ensaio' (texto) não.
CABECAS_METODO = {"ensaio", "ensaios", "análise", "análises", "simulação", "simulações"}
# Técnicas pelo sufixo: voltametria, perfilometria, espectrometria, microscopia, …
SUFIXOS_METODO = ("metria", "metrias", "scopia", "scopias")
NAO_SUFIXO = {"simetria", "simetrias", "assimetria", "assimetrias", "geometria", "geometrias", "trigonometria"}
# Adjetivos e particípios que não especificam o método ('análise detalhada', 'questionário aplicado').
NAO_MODIFICA = {"detalhada", "detalhado", "aprofundada", "aprofundado", "profunda", "profundo", "cuidada",
                "cuidadosa", "exaustiva", "breve", "sucinta", "rigorosa", "minuciosa", "final", "global", "geral",
                "inicial", "preliminar", "extensiva", "crítica", "crítico", "seguinte", "seguintes", "referido",
                "referida", "referidos", "referidas", "mesmo", "mesma", "mesmos", "mesmas", "próprio", "própria",
                "principal", "principais", "diferentes", "vários", "várias", "diversos", "diversas", "novo", "nova",
                "presente", "atual", "anterior", "posterior", "comparativa", "comparativo", "semelhante",
                "semelhantes", "similar", "similares", "idêntico", "idêntica", "idênticos", "idênticas", "análogo",
                "análoga", "análogos", "análogas", "futuro", "futura", "futuros", "futuras", "subsequente",
                "subsequentes", "existente", "existentes", "presentes", "relativo", "relativa", "relativos",
                "relativas", "efetivo", "efetiva", "efetivos", "efetivas", "adicional", "adicionais", "prévio",
                "prévia", "prévios", "prévias", "possível", "possíveis", "necessário", "necessária",
                "necessários", "necessárias", "importante", "importantes", "simples", "completo", "completa",
                "pequeno", "pequena", "pequenos", "pequenas", "grande", "grandes"}
PARTICIPIOS_VERBAIS = re.compile(
    r"(?:aplicad|realizad|utilizad|usad|desenvolvid|efetuad|conduzid|feit|adotad|construíd|validad|elaborad|"
    r"administrad|basead|obtid|recolhid|selecionad|propost|apresentad|descrit|seguid|implementad|recorrid)"
    r"(?:o|a|os|as)")                                 # só a forma completa: 'descrito' sim, 'descritiva' não
# Complementos que não especificam o método: 'de natureza qualitativa', e os genéricos 'análise de dados',
# 'análise de resultados' (como 'recolha de dados').
NAO_COMPLEMENTO = {"natureza", "tipo", "forma", "acordo", "base", "modo", "cariz", "índole", "carácter", "caráter",
                   "dados", "resultados", "informação", "informações", "situações", "problemas", "questões"}
LATIM = {"vitro", "vivo", "situ", "silico"}           # 'ensaios in vitro'
# Distritos, regiões e os concelhos dos distritos de Braga e Viana do Castelo (com maiúscula: o
# dicionário compara a forma exata, para não apanhar 'guarda' ou 'caminha').
LOCAIS = [
    "Aveiro", "Beja", "Braga", "Bragança", "Castelo Branco", "Coimbra", "Évora", "Faro", "Guarda", "Leiria",
    "Lisboa", "Portalegre", "Porto", "Santarém", "Setúbal", "Viana do Castelo", "Vila Real", "Viseu",
    "Açores", "Madeira", "Minho", "Alto Minho", "Alentejo", "Algarve", "Trás-os-Montes", "Douro",
    "Amares", "Barcelos", "Cabeceiras de Basto", "Celorico de Basto", "Esposende", "Fafe", "Guimarães",
    "Póvoa de Lanhoso", "Terras de Bouro", "Vieira do Minho", "Vila Nova de Famalicão", "Vila Verde", "Vizela",
    "Arcos de Valdevez", "Caminha", "Melgaço", "Monção", "Paredes de Coura", "Ponte da Barca", "Ponte de Lima",
    "Valença", "Vila Nova de Cerveira",
]
# Um "local" do spaCy que começa por uma destas palavras é uma organização ('Hospital de Braga').
INSTITUICOES = {
    "hospital", "câmara", "centro", "escola", "agrupamento", "universidade", "instituto", "faculdade",
    "associação", "fundação", "junta", "município", "ministério", "museu", "biblioteca", "serviço",
    "serviços", "direção", "direção-geral", "comissão", "banco", "santa", "clínica", "unidade", "laboratório",
    "departamento", "agência", "autoridade", "tribunal", "conselho", "empresa", "grupo", "cooperativa",
    "federação", "sociedade", "instituição", "colégio", "jardim", "lar", "creche", "teatro", "companhia",
    "assembleia", "secretaria", "observatório", "arquivo", "casa",
}
# Versão 1 (22 nov, vista no dev sem os reservados): o NER marca como ORG muitas siglas que não são
# organizações (NEE, GRH, FTIR, SMED) e como LOC símbolos químicos (Ti, Ag) e 'Estado'. Uma sigla só
# conta como ORG se estiver nesta lista.
# Versão 2: também se procuram diretamente no texto. Saíram 'IPSS' (é um tipo de instituição, não um
# nome) e 'APA' (quase sempre as normas de citação).
SIGLAS_ORG = {"UE", "ONU", "OCDE", "OMS", "UNESCO", "UNICEF", "NATO", "OTAN", "FMI", "BCE", "INE", "FCT",
              "GNR", "PSP", "SNS", "CPLP", "EDP", "CTT", "CERN", "ESA", "NASA", "OIT", "DGS", "DGE",
              "ANQEP", "IEFP", "INEM", "IPMA", "INL", "UMinho", "FEUP", "ISEP", "IPCA", "IPVC"}
SIGLAS_LOC = {"EUA", "USA", "UK", "RU", "PALOP"}
NAO_ENTIDADES = {"Estado", "Estados", "S.A.", "Lda.", "Lda"}   # palavras soltas que o NER marca como ORG ou LOC
PREPOSICOES = {"em", "no", "na", "nos", "nas", "de", "do", "da", "dos", "das", "ao", "à", "aos", "às",
               "para", "pelo", "pela", "o", "a", "os", "as"}
DE = {"de", "do", "da", "dos", "das"}
# Versão 2. Áreas e disciplinas, que o NER marca como ORG ou LOC ('Gestão de Recursos Humanos',
# 'Relações Públicas'): o guia diz que não são organizações. Compara-se a primeira palavra.
AREAS = {"gestão", "computação", "engenharia", "ciência", "ciências", "ensino", "educação", "comunicação",
         "relações", "indústria", "ergonomia", "saúde", "direito", "economia", "marketing", "psicologia",
         "sociologia", "arquitetura", "design", "informática", "matemática", "física", "química", "biologia",
         "medicina", "enfermagem", "história", "filosofia", "literatura", "música", "turismo", "emprego",
         "vestuário", "análise", "contabilidade", "finanças", "logística", "geografia", "antropologia",
         "linguística", "tradução", "nutrição", "farmácia", "biotecnologia", "robótica", "eletrónica", "mecânica",
         "sistema", "sistemas", "política", "políticas", "avaliação", "infância", "formação"}   # 'Sistema de Gestão de Qualidade'
# Programas e projetos não são ORG (decisão 2 do guia): compara-se a primeira palavra.
PROGRAMAS = {"erasmus", "erasmus+", "horizonte", "horizon"}
# Escalas e instrumentos com nome próprio não são ORG nem METODO (decisões 6 e 12 do guia).
INSTRUMENTOS = {"escala", "scale", "questionário", "questionnaire", "inventário", "inventory", "índice", "index",
                "teste", "test"}
GENTILICOS = {"português", "portuguesa", "portugueses", "portuguesas", "europeu", "europeia", "europeus",
              "europeias", "brasileiro", "brasileira", "brasileiros", "brasileiras", "espanhol", "espanhola",
              "espanhóis", "espanholas", "minhoto", "minhota", "minhotos", "minhotas", "nacional", "internacional"}
# Regiões compostas e acidentes geográficos: 'sul do Brasil', 'serra do Gerês', 'rio Ave'.
DIRECOES = {"norte", "sul", "este", "oeste", "leste", "nordeste", "noroeste", "sudeste", "sudoeste"}
ACIDENTES = {"serra", "rio", "ribeira", "vale", "monte", "ilha", "ilhas", "lagoa", "praia", "baía", "península",
             "arquipélago", "estuário"}
_NUM = r"\d+(?:[ .,]\d{3})*"                     # versão 2: também '1,855'
# Números por extenso ('trinta professores'); 'um' e 'uma' ficam de fora (são quase sempre artigos).
NUM_EXTENSO = {"dois", "duas", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze",
               "treze", "catorze", "quinze", "dezasseis", "dezassete", "dezoito", "dezanove", "vinte", "trinta",
               "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa", "cem", "duzentos", "duzentas",
               "trezentos", "trezentas", "quatrocentos", "quatrocentas", "quinhentos", "quinhentas", "mil"}
_EXTENSO = (r"(?:" + "|".join(sorted(NUM_EXTENSO, key=len, reverse=True)) + r")"
            r"(?:\s+e\s+(?:um|uma|dois|duas|três|quatro|cinco|seis|sete|oito|nove))?")   # 'vinte e cinco'
_QUEM = (r"participantes|inquiridos|inquiridas|respondentes|alunos|alunas|estudantes|professores|professoras|"
         r"docentes|educadores|educadoras|crianças|pacientes|doentes|utentes|indivíduos|sujeitos|enfermeiros|"
         r"enfermeiras|médicos|psicólogos|cuidadores|cuidadoras|trabalhadores|trabalhadoras|colaboradores|"
         r"colaboradoras|funcionários|funcionárias|diplomados|diplomadas|licenciados|mestrandos|doutorandos|"
         r"empregadores|voluntários|reclusos|militares|bebés|recém-nascidos|casais|raparigas|rapazes|utilizadores|"
         r"peritos|especialistas|técnicos|líderes|chefias|empresários|empreendedores|agricultores|produtores|"
         r"residentes|moradores|visitantes|hóspedes|leitores|falantes|famílias|pais|mães|mulheres|homens|jovens|"
         r"adolescentes|idosos|entrevistados|consumidores|clientes|gestores|atletas|jogadores|turistas|cidadãos|"
         # unidades que não são pessoas (decisão 5 do guia)
         r"empresas|organizações|instituições|escolas|turmas|hospitais|municípios|autarquias|PMEs?|marcas|hotéis|"
         r"amostras|provetes|artigos")
# Só com algarismos: '230 questionários' são respostas; 'dois questionários' são instrumentos.
_SO_ALGARISMOS = r"respostas|questionários"
RE_AMOSTRA = re.compile(rf"\b[nN]\s*=\s*{_NUM}\b|\b(?:{_NUM}|{_EXTENSO})\s+(?:{_QUEM})\b|\b{_NUM}\s+(?:{_SO_ALGARISMOS})\b|"
                        rf"\bamostra\s+(?:de|com|constituída\s+por|composta\s+por|final\s+de)\s+{_NUM}\b", re.I)


def _config():
    """Lê e devolve o config.yaml como dicionário.
    Usada pelo main()."""
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- amostras
def caminhos(cfg):
    """Devolve os caminhos dos ficheiros de IDs da IE em annotations/ (avaliação, concordância, desenvolvimento)
    e do ie_amostras.json. Usada pelo ler_ids e pelo sortear_amostras."""
    d = Path(cfg["ie"]["anotacoes"])
    return {"avaliacao": d / "ie_avaliacao_ids.txt", "concordancia": d / "ie_concordancia_ids.txt",
            "desenvolvimento": d / "ie_desenvolvimento_ids.txt", "info": d / "ie_amostras.json"}


def ler_ids(cfg, nome):
    """Lê a lista de IDs de uma das amostras da IE ('avaliacao', 'concordancia' ou 'desenvolvimento').
    Usada por quase todas as etapas deste script e pelo custo (para não usar os documentos reservados)."""
    return caminhos(cfg)[nome].read_text(encoding="utf-8").split()


def sortear_amostras(cfg):
    """Sorteia, com a semente do config.yaml, os IDs do dev para a avaliação (100, dos quais 30 para a
    concordância) e para o desenvolvimento das regras (40). Chamada pelo main() (--amostras); recusa sortear
    outra vez, como o src.dados.split."""
    c, p = cfg["ie"], caminhos(cfg)
    if any(f.exists() for f in p.values()):
        raise SystemExit("as amostras da IE já foram sorteadas (annotations/): não se sorteiam outra vez")
    ids = np.array(load_dev()["id"])
    ordem = np.random.default_rng(cfg["seed"]).permutation(len(ids))
    avaliacao = ids[ordem[:c["n_avaliacao"]]]
    desenvolvimento = ids[ordem[c["n_avaliacao"]:c["n_avaliacao"] + c["n_desenvolvimento"]]]
    concordancia = avaliacao[:c["n_concordancia"]]          # a ordem já é aleatória
    assert not set(avaliacao) & set(desenvolvimento)
    p["avaliacao"].parent.mkdir(parents=True, exist_ok=True)
    for nome, v in [("avaliacao", avaliacao), ("concordancia", concordancia), ("desenvolvimento", desenvolvimento)]:
        p[nome].write_text("\n".join(v) + "\n", encoding="utf-8")
    info = {"data": dt.date.today().isoformat(), "seed": cfg["seed"], "origem": "load_dev()",
            "avaliacao": len(avaliacao), "concordancia (dentro da avaliacao)": len(concordancia),
            "desenvolvimento": len(desenvolvimento)}
    p["info"].write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def exportar(cfg):
    """Escreve os textos a anotar em data/interim/anotacao/ (JSONL: doc_id, text, label vazio), para a ferramenta
    de anotação. Chamada pelo main() (--exportar); não leva pré-anotações, para não influenciar o anotador."""
    dev = load_dev().set_index("id")
    INTERIM.mkdir(parents=True, exist_ok=True)
    out = {}
    for nome in ("avaliacao", "concordancia", "desenvolvimento"):
        ids = ler_ids(cfg, nome)
        with (INTERIM / f"ie_{nome}.jsonl").open("w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({"doc_id": i, "text": dev.loc[i, "resumo_pt"], "label": []}, ensure_ascii=False) + "\n")
        out[nome] = len(ids)
    return out


# ----------------------------------------------------------------------------- extração
def carregar_extrator():
    """Carrega o spaCy sem o parser e o lematizador e prepara os PhraseMatchers dos dicionários (métodos pelo
    LOWER, locais e siglas pelo ORTH). Usada pelo extrair_textos e pelo custo; devolve (nlp, matchers)."""
    # O morphologizer dá a classe gramatical, que serve para alargar os spans aos modificadores.
    nlp = spacy.load(MODELO, disable=["parser", "lemmatizer"])
    matchers = {"METODO": PhraseMatcher(nlp.vocab, attr="LOWER"), "LOC": PhraseMatcher(nlp.vocab, attr="ORTH"),
                "siglas": PhraseMatcher(nlp.vocab, attr="ORTH")}
    matchers["METODO"].add("METODO", list(nlp.tokenizer.pipe(METODOS)))
    matchers["LOC"].add("LOC", list(nlp.tokenizer.pipe(LOCAIS)))
    matchers["siglas"].add("METODO", list(nlp.tokenizer.pipe(sorted(SIGLAS_METODO))))
    matchers["siglas"].add("ORG", list(nlp.tokenizer.pipe(sorted(SIGLAS_ORG))))
    return nlp, matchers


def _span(doc, a, b, tipo, prioridade=1):
    """Converte os tokens a..b-1 de um doc em posições em caracteres, com o tipo e a prioridade (1: regras;
    0: NER do spaCy). Usada por todas as regras (_org_loc, _metodos, _amostras, siglas) e pelo extrair."""
    return {"inicio": doc[a:b].start_char, "fim": doc[a:b].end_char, "tipo": tipo, "prioridade": prioridade}


def _sem_sobreposicoes(spans):
    """Resolve spans sobrepostos: fica o mais longo e, em caso de empate, o das regras ganha ao do NER.
    Usada pelo extrair e pelo _siglas_entre_parenteses."""
    out = []
    for s in sorted(spans, key=lambda s: (-(s["fim"] - s["inicio"]), -s["prioridade"], s["inicio"])):
        if all(s["fim"] <= o["inicio"] or s["inicio"] >= o["fim"] for o in out):
            out.append(s)
    return sorted(out, key=lambda s: s["inicio"])


def _e_sigla(palavra):
    """Diz se uma palavra é uma sigla ('PNPG', 'UMinho', 'PMEs', 'GC-MS'): começa por maiúscula e tem pelo menos
    duas. Usada pelo _org_loc, pelo _metodos e pelo _siglas_entre_parenteses."""
    return bool(re.fullmatch(r"[A-Z][A-Za-z0-9&-]{1,19}", palavra)) and sum(c.isupper() for c in palavra) >= 2


def _tecnica_por_sufixo(t):
    """Diz se um token é uma técnica pelo sufixo ('-metria', '-scopia', …), tirando as palavras de NAO_SUFIXO.
    Usada pelo _metodos (para marcar o método) e pelo _modificador (para não o tomar como adjetivo)."""
    return t.lower_.endswith(SUFIXOS_METODO) and t.lower_ not in NAO_SUFIXO


def _instituicao(palavra):
    """Diz se uma palavra é um tipo de instituição ('hospital', 'universidades'), no singular ou no plural.
    Usada pelo _org_loc, para aceitar ou alargar uma ORG do NER."""
    singulares = {palavra, palavra[:-1] if palavra.endswith("s") else palavra,
                  palavra[:-3] + "ão" if palavra.endswith("ões") else palavra,
                  palavra[:-3] + "al" if palavra.endswith("ais") else palavra}
    return bool(singulares & INSTITUICOES)


def _modificador(t, participios=True):
    """Diz se um token é um adjetivo ou particípio que especifica o nome ('semiestruturadas', 'angolanos'), sem os
    particípios dos verbos de ação ('aplicado', 'realizadas'). Usada pelo _alargar."""
    adjetivo = t.pos_ == "ADJ" or (participios and t.pos_ == "VERB" and "Part" in t.morph.get("VerbForm"))
    return (adjetivo and t.lower_ not in NAO_MODIFICA and not PARTICIPIOS_VERBAIS.fullmatch(t.lower_)
            and not _tecnica_por_sufixo(t))


def _alargar(doc, b, complemento=True, participios=True):
    """Devolve o novo fim de um span que acaba no token b-1, alargado para a direita aos modificadores e a um
    complemento sem artigo ('entrevistas semiestruturadas', 'espectroscopia de impedância eletroquímica').
    Usada pelo _metodos e pelo _amostras."""
    # Regras:
    # - modificadores: 'pesquisa qualitativa, quantitativa e descritiva', 'ensaio não destrutivo';
    # - um complemento sem artigo, no máximo: 'empresas de trabalho temporário'. Com artigo ('dos casos')
    #   ou com um número ('de duas turmas', regra 11 do guia) não se alarga.
    # participios=False: só adjetivos ('12 participantes formados ou com experiência' fica '12 participantes').
    mod = lambda t: _modificador(t, participios)
    while b < len(doc):
        t = doc[b]
        if b + 1 < len(doc) and t.lower_ == "in" and doc[b + 1].lower_ in LATIM:
            b += 2
        elif mod(t):
            b += 1
        elif b + 1 < len(doc) and t.text in {",", "e", "ou"} and mod(doc[b - 1]) and mod(doc[b + 1]):
            b += 2
        elif b + 1 < len(doc) and t.lower_ == "não" and mod(doc[b + 1]):
            b += 2
        elif (complemento and b + 1 < len(doc) and t.lower_ in {"de", "por"} and doc[b + 1].pos_ == "NOUN"
              and not doc[b + 1].like_num and doc[b + 1].lower_ not in NUM_EXTENSO | NAO_COMPLEMENTO):
            b += 2
            complemento = False
        else:
            break
    return b


def _alargar_local(doc, a):
    """Devolve o novo início de um local, alargado para a esquerda: 'Brasil' -> 'sul do Brasil', 'Gerês' ->
    'serra do Gerês', 'Ave' -> 'rio Ave'. Usada pelo _org_loc e pelo extrair (locais do dicionário)."""
    if a >= 2 and doc[a - 1].lower_ in DE and doc[a - 2].lower_ in DIRECOES | ACIDENTES:
        return a - 2
    if a >= 1 and doc[a - 1].lower_ in ACIDENTES:
        return a - 1
    return a


def _coordenados(doc, b):
    """Devolve o novo fim de 'Universidades do Minho e do Algarve': com o nome no plural, um 'e do …' a seguir
    continua o mesmo span (regra 13 do guia). Usada pelo _org_loc."""
    if b + 2 < len(doc) and doc[b].lower_ == "e" and doc[b + 1].lower_ in DE and doc[b + 2].is_title:
        b += 3
        while b < len(doc) and doc[b].is_title:
            b += 1
    return b


def _org_loc(doc):
    """Devolve as ORG e os LOC do NER do spaCy, filtrados e corrigidos (deita fora as pessoas e o MISC, alarga
    os locais e as instituições coordenadas). Usada pelo extrair."""
    spans = []
    for e in doc.ents:
        rotulo = e.label_                              # uma fatia do span perde a etiqueta
        if rotulo not in ("ORG", "LOC"):               # PER e MISC saem
            continue
        while len(e) > 1 and (e[0].is_lower or e[0].lower_ in PREPOSICOES):   # 'em Portugal' -> 'Portugal'
            e = e[1:]
        primeira = e[0].lower_
        tipo = "ORG" if rotulo == "LOC" and len(e) > 1 and _instituicao(primeira) else rotulo
        um = e.text if len(e) == 1 else None
        if um and (len(um) <= 2 or um in NAO_ENTIDADES or primeira in GENTILICOS or e[0].pos_ == "ADJ"):
            continue                                   # 'Ti', 'Estado', 'Portuguesa', 'Pequenas'
        if e[0].is_lower or primeira in AREAS | PROGRAMAS or any(t.lower_ in INSTRUMENTOS for t in e):
            continue                                   # 'betão', 'Relações Públicas', 'Erasmus', 'Escala Territorial'
        if any(c.isdigit() for c in e.text) and not _instituicao(primeira):
            continue                                   # 'CoFe2O4', 'COVID-19', 'AC 10'
        if _e_sigla(e[0].text) and e[0].text not in (SIGLAS_ORG if tipo == "ORG" else SIGLAS_LOC):
            continue                                   # sigla desconhecida: NEE, FTIR, 'ITV portuguesa'
        a, b = e.start, e.end
        if tipo == "LOC":
            a = _alargar_local(doc, a)
        elif primeira not in INSTITUICOES and _instituicao(primeira):
            b = _coordenados(doc, b)                   # nome de instituição no plural
        spans.append(_span(doc, a, b, tipo, prioridade=0))
    return spans


def _metodos(doc, matchers):
    """Encontra os métodos: dicionário, siglas, sufixos ('voltametria') e cabeças com modificador ('ensaio
    monotónico'), alargados com o _alargar. Usada pelo extrair."""
    candidatos = [(a, b) for _, a, b in matchers["METODO"](doc)]
    for i, t in enumerate(doc):
        if _tecnica_por_sufixo(t):
            candidatos.append((i, i + 1))
        elif t.lower_ in CABECAS_METODO and _alargar(doc, i + 1) > i + 1:
            candidatos.append((i, i + 1))
    spans = []
    for a, b in candidatos:
        if b < len(doc) and _e_sigla(doc[b].text) and doc[b].text not in SIGLAS_METODO:
            continue                                   # 'Questionário TUE': instrumento com nome (regra 12)
        spans.append(_span(doc, a, _alargar(doc, b, complemento=(b - a == 1)), "METODO"))
    return spans


def _amostras(doc):
    """Encontra as amostras com expressões regulares, alargadas ao nome e aos modificadores ('amostra de 219
    funcionários', '40 alunos angolanos'); em '20 alunos de duas turmas' só conta '20 alunos' (regra 11 do
    guia). Usada pelo extrair."""
    spans, fins = [], set()
    for m in RE_AMOSTRA.finditer(doc.text):
        s = doc.char_span(m.start(), m.end(), alignment_mode="expand")
        a, b = s.start, s.end
        if a >= 2 and doc[a - 1].lower_ in DE | {"em"} and a - 1 in fins:
            continue                                   # grupos de onde vem a amostra já contada
        if doc[b - 1].like_num and b < len(doc) and doc[b].pos_ == "NOUN":
            b += 1                                     # 'N = 6 estudos'
        b = _alargar(doc, b, participios=False)
        fins.add(b)
        spans.append(_span(doc, a, b, "AMOSTRA"))
    return spans


def _siglas_entre_parenteses(doc, ents):
    """Regra 5 do guia: 'Parque Nacional da Peneda-Gerês (PNPG)' e 'EAs (Algoritmos Evolucionários)' dão
    também a sigla, com o tipo do nome por extenso. Usada pelo extrair, depois das outras regras."""
    novas = []
    for s in ents:
        if s["tipo"] == "AMOSTRA":
            continue
        span = doc.char_span(s["inicio"], s["fim"], alignment_mode="expand")
        a, b = span.start, span.end
        if b + 2 < len(doc) and doc[b].text == "(" and _e_sigla(doc[b + 1].text) and doc[b + 2].text == ")":
            novas.append(_span(doc, b + 1, b + 2, s["tipo"]))
        if a >= 2 and b < len(doc) and doc[a - 1].text == "(" and doc[b].text == ")" and _e_sigla(doc[a - 2].text):
            novas.append(_span(doc, a - 2, a - 1, s["tipo"]))
    return _sem_sobreposicoes(ents + novas)


def extrair(doc, matchers):
    """Junta as entidades de um documento do spaCy (NER filtrado, métodos, amostras, dicionário de locais e siglas)
    e tira as sobreposições: [{inicio, fim, tipo, texto}], com posições em caracteres. Usada pelo
    extrair_textos e pelo custo."""
    amostras = _amostras(doc)
    sobrepoe = lambda s, o: s["inicio"] < o["fim"] and o["inicio"] < s["fim"]
    # '230 questionários válidos' é uma contagem: o método que se sobrepõe a uma AMOSTRA sai.
    metodos = [m for m in _metodos(doc, matchers) if not any(sobrepoe(m, a) for a in amostras)]
    spans = _org_loc(doc) + metodos + amostras
    spans += [_span(doc, _alargar_local(doc, a), b, "LOC") for _, a, b in matchers["LOC"](doc)]
    spans += [_span(doc, a, b, doc.vocab.strings[r]) for r, a, b in matchers["siglas"](doc)]
    ents = _siglas_entre_parenteses(doc, _sem_sobreposicoes(spans))
    return [{"inicio": s["inicio"], "fim": s["fim"], "tipo": s["tipo"], "texto": doc.text[s["inicio"]:s["fim"]]}
            for s in ents]


def extrair_textos(textos):
    """Carrega o extrator e extrai as entidades de uma lista de textos (uma lista de entidades por texto).
    Usada pelo desenvolvimento, pelo avaliar, pelo prototipo e pela demo."""
    nlp, matchers = carregar_extrator()
    return [extrair(d, matchers) for d in nlp.pipe(textos, batch_size=64)]


# ----------------------------------------------------------------------------- avaliação
def _corresponde(g, p, modo):
    """Diz se uma entidade prevista corresponde a uma do ouro: mesmo tipo e, no modo 'exata', as mesmas
    posições; no modo 'parcial', basta sobreporem-se. Usada pelo contagens."""
    if g["tipo"] != p["tipo"]:
        return False
    if modo == "exata":
        return g["inicio"] == p["inicio"] and g["fim"] == p["fim"]
    return g["inicio"] < p["fim"] and p["inicio"] < g["fim"]      # parcial: sobrepõem-se


def contagens(ouro, previsto, modo, tipos):
    """Conta {tipo: [vp, fp, fn]} somados sobre os documentos; cada entidade do ouro corresponde a uma só
    previsão. Usada pelo tabela_prf, para os valores e para cada reamostragem do bootstrap."""
    c = {t: [0, 0, 0] for t in tipos}
    for g_doc, p_doc in zip(ouro, previsto):
        livres = list(p_doc)
        for g in g_doc:
            par = next((p for p in livres if _corresponde(g, p, modo)), None)
            if par is not None:
                livres.remove(par)
                c[g["tipo"]][0] += 1
            else:
                c[g["tipo"]][2] += 1
        for p in livres:
            c[p["tipo"]][1] += 1
    return c


def prf(vp, fp, fn):
    """Calcula a precisão, a cobertura (recall) e o F1 a partir de vp, fp e fn (0 quando não há denominador).
    Usada pelo tabela_prf."""
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def tabela_prf(ouro, previsto, tipos, seed, n_boot=1000):
    """Calcula P, R e F1 por tipo e no total, com correspondência exata e parcial, e IC95% por bootstrap
    (reamostrando documentos, semente do config.yaml). Usada pelo concordancia, pelo desenvolvimento e
    pelo avaliar."""
    rng = np.random.default_rng(seed)
    linhas = []
    for modo in ("exata", "parcial"):
        c = contagens(ouro, previsto, modo, tipos)
        por_doc = [contagens([g], [p], modo, tipos) for g, p in zip(ouro, previsto)]
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(ouro), len(ouro))
            soma = {t: np.sum([por_doc[i][t] for i in idx], axis=0) for t in tipos}
            boot.append({t: prf(*soma[t]) for t in tipos} | {"total": prf(*np.sum(list(soma.values()), axis=0))})
        for t in tipos + ["total"]:
            v = c[t] if t != "total" else list(np.sum(list(c.values()), axis=0))
            p, r, f = prf(*v)
            b = np.array([x[t] for x in boot])
            lo, hi = np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
            linhas.append({"correspondencia": modo, "tipo": t, "ouro": int(v[0] + v[2]), "previstas": int(v[0] + v[1]),
                           "P": round(p, 3), "P_ic95": f"{lo[0]:.3f}–{hi[0]:.3f}", "R": round(r, 3),
                           "R_ic95": f"{lo[1]:.3f}–{hi[1]:.3f}", "F1": round(f, 3), "F1_ic95": f"{lo[2]:.3f}–{hi[2]:.3f}"})
    return pd.DataFrame(linhas)


def ler_doccano(path):
    """Lê uma exportação JSONL do doccano para {doc_id: (texto, [entidades])}. Nos ficheiros de annotations/ não
    há texto (só doc_id e posições): vem do corpus. Usada por todas as etapas que leem anotações."""
    linhas = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    corpus = None if all("text" in d for d in linhas) else load_dev().set_index("id")["resumo_pt"]
    out = {}
    for d in linhas:
        texto = d["text"] if corpus is None else corpus[d["doc_id"]]
        ents = [{"inicio": a, "fim": b, "tipo": t} for a, b, t in d.get("label", [])]
        out[d["doc_id"]] = (texto, sorted(ents, key=lambda e: e["inicio"]))
    return out


def guardar(path_doccano, nome, cfg):
    """Copia uma exportação do doccano para annotations/ie_<nome>.jsonl só com doc_id e posições, para os resumos
    não irem para o git. Chamada pelo main() (--guardar)."""
    dev = load_dev().set_index("id")
    destino = Path(cfg["ie"]["anotacoes"]) / f"ie_{nome}.jsonl"
    with destino.open("w", encoding="utf-8") as f:
        for i, (texto, ents) in sorted(ler_doccano(path_doccano).items()):
            assert texto == dev.loc[i, "resumo_pt"], f"{i}: o texto anotado não é o resumo do corpus"
            assert all(e["tipo"] in cfg["ie"]["tipos"] for e in ents), f"{i}: tipo desconhecido"
            f.write(json.dumps({"doc_id": i, "label": [[e["inicio"], e["fim"], e["tipo"]] for e in ents]},
                               ensure_ascii=False) + "\n")
    return destino


def concordancia(path_a, path_b, cfg):
    """Calcula o F1 entre os dois anotadores nos documentos em comum (o F1 é simétrico: A como ouro, B como
    previsão). Chamada pelo main() (--concordancia), que grava o concordancia.csv."""
    a, b = ler_doccano(path_a), ler_doccano(path_b)
    comuns = sorted(set(a) & set(b))
    assert set(comuns) <= set(ler_ids(cfg, "avaliacao")), "documentos fora da amostra de avaliação"
    assert all(a[i][0] == b[i][0] for i in comuns), "o texto difere entre as duas anotações"
    t = tabela_prf([a[i][1] for i in comuns], [b[i][1] for i in comuns], cfg["ie"]["tipos"], cfg["seed"])
    return t.rename(columns={"P": "P (B face a A)", "R": "R (B face a A)"}), len(comuns)


# ----------------------------------------------------------------------------- resolução e ouro
# A decisão em cada discordância é dos membros: aqui só se listam os casos e se aplicam
# as decisões escritas na folha ("A" ou "B": fica a versão desse anotador, incluindo "nada").
FOLHA = INTERIM / "discordancias_concordancia.md"


def _tuplos(doc):
    """Devolve as entidades de um documento anotado como um conjunto de (inicio, fim, tipo), para comparar.
    Usada pelo discordancias e pelo construir_ouro."""
    return {(e["inicio"], e["fim"], e["tipo"]) for e in doc[1]}


def discordancias(a, b, ids):
    """Lista os casos em que A e B diferem (correspondência exata): [(doc_id, caso, entidade de A, entidade de
    B)]; uma entidade de A que se sobrepõe a duas de B entra em dois casos. Usada pelo folha e pelo resolucao."""
    casos = []
    for i in ids:
        ea, eb = _tuplos(a[i]), _tuplos(b[i])
        so_a, so_b = sorted(ea - eb), sorted(eb - ea)
        usados = set()
        for x in so_a:
            par = [y for y in so_b if y[0] < x[1] and x[0] < y[1]]
            for y in par:
                usados.add(y)
                caso = "fronteira" if x[2] == y[2] else ("tipo" if x[:2] == y[:2] else "fronteira e tipo")
                casos.append((i, caso, x, y))
            if not par:
                casos.append((i, "só A", x, None))
        casos += [(i, "só B", None, y) for y in so_b if y not in usados]
    return casos


def _linha_folha(texto, caso, x, y):
    """Escreve a linha da folha de um caso, sem a coluna da decisão; serve também para reconhecer o caso ao ler
    a folha preenchida. Usada pelo folha e pelo resolucao."""
    cel = lambda e: f"«{texto[e[0]:e[1]]}» {e[2]}" if e else "—"
    ini, fim = min(e[0] for e in (x, y) if e), max(e[1] for e in (x, y) if e)
    ctx = (texto[max(0, ini - 60):ini] + "**[" + texto[ini:fim] + "]**" + texto[fim:fim + 60]).replace("\n", " ")
    return f"| {caso} | {cel(x)} | {cel(y)} | {ctx}"


def folha(cfg):
    """Escreve a folha das discordâncias A/B nos 30 da concordância, para o grupo decidir; tem texto dos resumos,
    por isso fica em data/interim/. Chamada pelo main() (--folha); recusa reescrevê-la, porque pode já ter
    as decisões do grupo."""
    if FOLHA.exists():
        raise SystemExit(f"{FOLHA} já existe e pode ter as decisões do grupo: não se reescreve")
    d = Path(cfg["ie"]["anotacoes"])
    a, b = ler_doccano(d / "ie_A.jsonl"), ler_doccano(d / "ie_B.jsonl")
    ids = ler_ids(cfg, "concordancia")
    casos = discordancias(a, b, ids)
    linhas = ["# Discordâncias entre A e B nos 30 da concordância (correspondência exata)", "",
              "Fora do git: tem texto dos resumos. Gerada por script; a decisão em cada caso é do grupo.",
              "Os números dos documentos seguem a ordem de `ie_concordancia.jsonl` (a mesma do anotador B).", "",
              "Legenda: *fronteira* = A e B marcaram o mesmo tipo com spans que se sobrepõem; *tipo* = mesmo span, "
              "tipo diferente; *só A* / *só B* = o outro não marcou nada ali.", ""]
    for k, i in enumerate(ids, 1):
        doc = [c for c in casos if c[0] == i]
        if doc:
            linhas += [f"## Documento {k} — {i.split('/')[-1]}", "", "| caso | A | B | contexto | decisão |",
                       "|---|---|---|---|---|"]
            linhas += [_linha_folha(a[i][0], caso, x, y) + " |  |" for _, caso, x, y in doc] + [""]
    FOLHA.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return FOLHA, len(casos)


def ler_folha(path, cfg):
    """Lê a folha preenchida pelo grupo e devolve {(doc_id, linha sem a decisão): decisão}.
    Usada pelo resolucao."""
    curto = {i.split("/")[-1]: i for i in ler_ids(cfg, "concordancia")}
    doc, out = None, {}
    for l in Path(path).read_text(encoding="utf-8").split("\n"):
        l = l.strip()
        if l.startswith("## Documento"):
            doc = curto[l.split("—")[-1].strip()]
        elif doc and l.startswith("| ") and not l.startswith("| caso |"):
            prefixo, decisao = l.removesuffix("|").rsplit("|", 1)
            assert (doc, prefixo.strip()) not in out, f"linha repetida na folha: {prefixo[:80]}"
            out[(doc, prefixo.strip())] = decisao.strip()
    return out


def resolucao(path_folha, cfg):
    """Confere a folha preenchida com as discordâncias atuais e guarda as decisões (só A ou B) em
    annotations/ie_resolucao.jsonl, só com posições (sem texto). Chamada pelo main() (--resolucao)."""
    d = Path(cfg["ie"]["anotacoes"])
    a, b = ler_doccano(d / "ie_A.jsonl"), ler_doccano(d / "ie_B.jsonl")
    casos = discordancias(a, b, ler_ids(cfg, "concordancia"))
    chaves = [(i, _linha_folha(a[i][0], caso, x, y).strip()) for i, caso, x, y in casos]
    assert len(set(chaves)) == len(casos), "dois casos com a mesma linha na folha"
    decisoes = ler_folha(path_folha, cfg)
    assert set(decisoes) == set(chaves), "a folha não corresponde às discordâncias atuais entre ie_A e ie_B"
    invalidas = {k[1][:80]: v for k, v in decisoes.items() if v not in ("A", "B")}
    assert not invalidas, f"decisões que não são A nem B: {invalidas}"
    destino = d / "ie_resolucao.jsonl"
    with destino.open("w", encoding="utf-8") as f:
        for chave, (i, caso, x, y) in zip(chaves, casos):
            f.write(json.dumps({"doc_id": i, "caso": caso, "A": list(x) if x else None, "B": list(y) if y else None,
                                "decisao": decisoes[chave]}, ensure_ascii=False) + "\n")
    return destino, collections.Counter(decisoes.values())


def construir_ouro(cfg):
    """Constrói o annotations/ie_ouro.jsonl: nos 70 reservados anotados só pelo A, a anotação do A; nos 30 da
    concordância, as entidades em que A e B concordam mais as escolhidas pelo grupo nas discordâncias.
    Chamada pelo main() (--ouro)."""
    d = Path(cfg["ie"]["anotacoes"])
    a, b = ler_doccano(d / "ie_A.jsonl"), ler_doccano(d / "ie_B.jsonl")
    reservados, conc = ler_ids(cfg, "avaliacao"), ler_ids(cfg, "concordancia")
    assert set(a) == set(reservados) and set(b) == set(conc), "o A tem de ter os 100 e o B os 30"
    res = [json.loads(l) for l in (d / "ie_resolucao.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Uma entidade em discordância fica se o grupo escolheu o lado dela em todos os casos em que aparece.
    escolhida = collections.defaultdict(set)
    for r in res:
        if r["A"]:
            escolhida[(r["doc_id"], tuple(r["A"]))].add(r["decisao"] == "A")
        if r["B"]:
            escolhida[(r["doc_id"], tuple(r["B"]))].add(r["decisao"] == "B")
    contraditorias = [k for k, v in escolhida.items() if len(v) > 1]
    assert not contraditorias, f"entidades com decisões contraditórias: {contraditorias}"
    ouro = {}
    for i in reservados:
        if i not in conc:
            ouro[i] = _tuplos(a[i])
            continue
        ea, eb = _tuplos(a[i]), _tuplos(b[i])
        assert {e for (j, e) in escolhida if j == i} == ea ^ eb, f"{i}: discordâncias sem decisão ou a mais"
        ouro[i] = (ea & eb) | {e for (j, e), v in escolhida.items() if j == i and v == {True}}
    destino = d / "ie_ouro.jsonl"
    with destino.open("w", encoding="utf-8") as f:
        for i in sorted(ouro):
            f.write(json.dumps({"doc_id": i, "label": [list(e) for e in sorted(ouro[i])]}, ensure_ascii=False) + "\n")
    sobrepostas = [(i, x, y) for i, s in ouro.items() for x in s for y in s if x < y and x[0] < y[1] and y[0] < x[1]]
    return destino, ouro, sobrepostas


def desenvolvimento(cfg):
    """Calcula P, R e F1 nos 40 de desenvolvimento, para afinar as regras (é otimista: as regras foram escritas a
    ver estes textos). Chamada pelo main() (--desenvolvimento); os erros, com contexto, vão para data/interim/."""
    ouro = ler_doccano(Path(cfg["ie"]["anotacoes"]) / "ie_desenvolvimento.jsonl")
    ids = sorted(ouro)
    assert set(ids) == set(ler_ids(cfg, "desenvolvimento")), "o ficheiro não tem os 40 de desenvolvimento"
    assert not set(ids) & set(ler_ids(cfg, "avaliacao")), "documentos reservados no desenvolvimento"
    previsto = extrair_textos([ouro[i][0] for i in ids])
    tabela = tabela_prf([ouro[i][1] for i in ids], previsto, cfg["ie"]["tipos"], cfg["seed"])

    erros = []                                         # correspondência exata
    for i, p_doc in zip(ids, previsto):
        texto, g_doc = ouro[i]
        chave = lambda e: (e["inicio"], e["fim"], e["tipo"])
        g, p = {chave(e) for e in g_doc}, {chave(e) for e in p_doc}
        for lado, falta, outro in (("falta (FN)", g - p, p), ("a mais (FP)", p - g, g)):
            for a, b, t in falta:
                fronteira = any(t == t2 and a < b2 and a2 < b for a2, b2, t2 in outro)
                erros.append({"tipo": t, "erro": lado + (", fronteira" if fronteira else ""), "doc": i.split("/")[-1],
                              "texto": texto[a:b], "contexto": texto[max(0, a - 50):b + 50].replace("\n", " ")})
    INTERIM.mkdir(parents=True, exist_ok=True)
    with (INTERIM / "erros_desenvolvimento.md").open("w", encoding="utf-8") as f:
        f.write("# Erros do extrator nos 40 de desenvolvimento (correspondência exata)\n")
        for t in cfg["ie"]["tipos"]:
            f.write(f"\n## {t}\n\n")
            for e in sorted((e for e in erros if e["tipo"] == t), key=lambda e: (e["erro"], e["texto"].lower())):
                f.write(f"- {e['erro']} | «{e['texto']}» | {e['doc']} | …{e['contexto']}…\n")
    return tabela, collections.Counter((e["tipo"], e["erro"]) for e in erros)


def avaliar(path_ouro, cfg):
    """Avaliação final da IE nos documentos reservados, feita uma vez, depois de congelar as regras; confere que o
    texto anotado é o resumo do corpus. Chamada pelo main() (--avaliar com --final)."""
    ouro = ler_doccano(path_ouro)
    reservados = set(ler_ids(cfg, "avaliacao"))
    assert set(ouro) == reservados, f"o ouro tem de ter exatamente os {len(reservados)} documentos reservados"
    dev = load_dev().set_index("id")
    ids = sorted(ouro)
    assert all(ouro[i][0] == dev.loc[i, "resumo_pt"] for i in ids), "o texto anotado não é o resumo do corpus"
    previsto = extrair_textos([ouro[i][0] for i in ids])
    return tabela_prf([ouro[i][1] for i in ids], previsto, cfg["ie"]["tipos"], cfg["seed"])


# ----------------------------------------------------------------------------- protótipo
def prototipo(cfg):
    """Extrai num subconjunto do dev SEM os reservados: estatísticas agregadas -> results/ie/; o grupo de
    desenvolvimento marcado no texto -> data/interim/anotacao/exemplos_ie.md (fora do git). Chamada pelo
    main() (--prototipo)."""
    dev = load_dev()
    reservados = set(ler_ids(cfg, "avaliacao"))
    livre = dev[~dev["id"].isin(reservados)]
    assert not set(livre["id"]) & reservados
    amostra = livre.sample(min(cfg["ie"]["n_prototipo"], len(livre)), random_state=cfg["seed"])
    ents = extrair_textos(amostra["resumo_pt"].tolist())
    tipos = cfg["ie"]["tipos"]
    todas = [e for d in ents for e in d]
    cont = collections.Counter(e["tipo"] for e in todas)
    info = {"documentos": len(amostra), "nota": f"dev sem os 100 reservados; versão {VERSAO} das regras",
            "entidades": {t: cont[t] for t in tipos},
            "%_documentos_com_pelo_menos_uma": {t: round(100 * np.mean([any(e["tipo"] == t for e in d) for d in ents]), 1)
                                               for t in tipos}}
    top = []
    for t in tipos:
        for texto, n in collections.Counter(e["texto"] for e in todas if e["tipo"] == t).most_common(15):
            top.append({"tipo": t, "texto": texto, "ocorrencias": n})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prototipo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(top).to_csv(OUT / "prototipo_top.csv", index=False)

    # O grupo de desenvolvimento, com as entidades marcadas, para afinar as regras.
    des = dev.set_index("id").loc[ler_ids(cfg, "desenvolvimento"), "resumo_pt"]
    INTERIM.mkdir(parents=True, exist_ok=True)
    with (INTERIM / "exemplos_ie.md").open("w", encoding="utf-8") as f:
        f.write("# Protótipo da IE no grupo de desenvolvimento (regras atuais; NÃO é anotação de referência)\n\n")
        for (i, texto), d in zip(des.items(), extrair_textos(des.tolist())):
            marcado, fim = "", 0
            for e in d:
                marcado += texto[fim:e["inicio"]] + f"[{e['texto']}]{{{e['tipo']}}}"
                fim = e["fim"]
            f.write(f"## {i}\n\n{marcado + texto[fim:]}\n\n")
    return info, pd.DataFrame(top)


def main():
    """Ponto de entrada (python -m src.extracao.extract --opção): cada opção é uma etapa da F8 (amostras,
    exportar, protótipo, guardar, desenvolvimento, concordância, folha, resolução, ouro, avaliar). A
    avaliação nos reservados só corre com --final, uma vez, ligada a um commit."""
    ap = argparse.ArgumentParser(description="Extração de informação (F8)")
    ap.add_argument("--amostras", action="store_true", help="sorteia os IDs (uma vez)")
    ap.add_argument("--exportar", action="store_true", help="textos para o doccano")
    ap.add_argument("--prototipo", action="store_true", help="extrai no dev sem os reservados")
    ap.add_argument("--guardar", nargs=2, metavar=("EXPORTACAO.jsonl", "NOME"),
                    help="guarda em annotations/ie_NOME.jsonl só doc_id e posições")
    ap.add_argument("--desenvolvimento", action="store_true", help="P, R e F1 nos 40 de desenvolvimento")
    ap.add_argument("--concordancia", nargs=2, metavar=("A.jsonl", "B.jsonl"))
    ap.add_argument("--folha", action="store_true", help="folha das discordâncias A/B -> data/interim/ (uma vez)")
    ap.add_argument("--resolucao", metavar="FOLHA.md", help="decisões do grupo -> annotations/ie_resolucao.jsonl")
    ap.add_argument("--ouro", action="store_true", help="annotations/ie_ouro.jsonl a partir do A, do B e da resolução")
    ap.add_argument("--avaliar", metavar="OURO.jsonl")
    ap.add_argument("--final", action="store_true", help="confirma a avaliação nos reservados (uma vez)")
    args = ap.parse_args()
    cfg = _config()
    pd.set_option("display.width", 200)
    if args.amostras:
        print(json.dumps(sortear_amostras(cfg), ensure_ascii=False, indent=1))
    elif args.exportar:
        print(f"exportados para {INTERIM}/: {exportar(cfg)}")
    elif args.prototipo:
        info, top = prototipo(cfg)
        print(json.dumps(info, ensure_ascii=False, indent=1))
        print(top.to_string(index=False))
        print(f"\nresultados em {OUT}/; exemplos em {INTERIM}/exemplos_ie.md")
    elif args.guardar:
        print(f"guardado em {guardar(*args.guardar, cfg)}")
    elif args.desenvolvimento:
        t, erros = desenvolvimento(cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / f"desenvolvimento_v{VERSAO}.csv", index=False)
        print(t.to_string(index=False))
        print("\nerros (exata):", dict(sorted(erros.items())))
        print(f"lista dos erros em {INTERIM}/erros_desenvolvimento.md")
    elif args.concordancia:
        t, n = concordancia(*args.concordancia, cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / "concordancia.csv", index=False)
        print(f"{n} documentos em comum\n{t.to_string(index=False)}")
    elif args.folha:
        destino, n = folha(cfg)
        print(f"{n} discordâncias em {destino} (a decisão é do grupo)")
    elif args.resolucao:
        destino, n = resolucao(args.resolucao, cfg)
        print(f"decisões guardadas em {destino}: {dict(n)}")
    elif args.ouro:
        destino, ouro, sobrepostas = construir_ouro(cfg)
        cont = collections.Counter(e[2] for s in ouro.values() for e in s)
        print(f"ouro em {destino}: {len(ouro)} documentos, {sum(cont.values())} entidades, {dict(cont)}")
        if sobrepostas:
            print(f"ATENÇÃO: {len(sobrepostas)} pares de entidades sobrepostas no ouro: {sobrepostas}")
    elif args.avaliar:
        if not args.final:
            raise SystemExit("a avaliação usa os documentos reservados e só se faz uma vez, depois de congelar "
                             "as regras: confirmar com --final")
        if (OUT / "avaliacao.csv").exists():
            raise SystemExit(f"{OUT}/avaliacao.csv já existe: a avaliação nos reservados só se faz uma vez")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        sujo = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True).stdout.strip()
        if sujo:
            raise SystemExit("há alterações por fazer commit: a avaliação tem de ficar ligada a um commit")
        t = avaliar(args.avaliar, cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        t.to_csv(OUT / "avaliacao.csv", index=False)
        info = {"data": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit, "versao_regras": VERSAO,
                "ouro": args.avaliar, "ouro_sha256": hashlib.sha256(Path(args.avaliar).read_bytes()).hexdigest(),
                "documentos": len(ler_ids(cfg, "avaliacao")), "seed_bootstrap": cfg["seed"]}
        (OUT / "avaliacao_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(t.to_string(index=False))
        print(json.dumps(info, ensure_ascii=False, indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
