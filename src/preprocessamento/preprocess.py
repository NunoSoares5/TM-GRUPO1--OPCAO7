"""Pré-processamento dos resumos (fase F4 do PLANO.md). Nenhuma das partes usa os rótulos.

1. Processamento sem estado, feito uma vez e guardado em cache (`processar`):
   - normalização Unicode (NFC);
   - reparação do hífen partido pelo PDF ("algo- ritmos" -> "algoritmos");
   - tokenização e lematização com o spaCy (pt_core_news_lg).
   Para cada documento ficam os termos (tokens com pelo menos 2 letras, em minúsculas), o lema e a
   classe gramatical de cada um. Saem números, pontuação, URLs e e-mails.
2. Variantes para a ablação (`termos`): normalização AO90, stopwords do NLTK e stemming (RSLP) ou
   lematização. Também não aprendem nada com os dados.
3. Texto corrido para os embeddings (`texto_corrido`): só NFC, hífen partido e AO90.

As stopwords de domínio ("estudo", "resultados", …) dependem da frequência nos dados, por isso não
estão aqui: ficam no max_df do vectorizer, dentro do Pipeline, ajustadas em cada fold.
A lista AO90 (src/recursos/ao90.tsv) foi construída uma vez a partir do dev (--ao90), revista à mão
e fica fixa. O teste só é processado no script da avaliação final: processar(load_test(final=True), …).

Uso (a partir da raiz do repositório):
    python -m src.preprocessamento.preprocess          # cache do dev (~8 min na 1.ª vez) e results/preprocessamento/
    python -m src.preprocessamento.preprocess --ao90   # regenera src/recursos/ao90.tsv a partir do dev
"""
import argparse
import collections
import hashlib
import json
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
import spacy
import yaml
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import RSLPStemmer

from src.dados.split import SEM_LIMPEZA, load_dev

MODELO = "pt_core_news_lg"
VERSAO = 2                      # mudar quando o processamento mudar: invalida a cache (2: classes gramaticais)
CAMPOS = ["resumo_pt", "titulo", "palavras_chave"]
CACHE = Path("data/interim/preprocess_dev.parquet")
CACHE_INFO = CACHE.with_suffix(".json")
AO90_TSV = Path("src/recursos/ao90.tsv")
OUT = Path("results/preprocessamento")
EXEMPLOS = Path("data/interim/exemplos_preprocessamento.md")


# ----------------------------------------------------------------------------- 1. sem estado
RE_HIFEN = re.compile(r"\b([^\W\d_]{2,})- ([^\W\d_]{2,})\b")
CONJUNCOES = {"e", "ou", "nem", "and", "or"}     # "pré- e pós-teste" fica como está


def reparar_hifen(texto, vocab, contagem=None):
    """Repara as palavras partidas pelo hífen de fim de linha do PDF: 'algo- ritmos' -> 'algoritmos',
    'auto- organização' -> 'auto-organização'; o resto fica como está. Usada pelo processar (parte sem
    estado) e pelo texto_corrido (texto dos embeddings)."""
    # Decide com o léxico do spaCy (externo aos nossos dados; as linhas dos vetores estão ordenadas por
    # frequência): fica a forma que existe no léxico e, se existirem as duas, a mais frequente.
    # Ficam como estão os casos seguidos de conjunção, com a 2.ª parte em maiúscula ('Portugal- China')
    # e os que não estão no léxico (em geral travessões: 'emoções- raiva, medo').
    def decidir(m):
        """Decide o que fazer a um caso 'a- b': juntar, restaurar o hífen ou deixar como está.
        Usada só dentro do reparar_hifen, uma vez por ocorrência; regista a decisão em `contagem`, se for dada."""
        a, b = m.group(1), m.group(2)
        linhas = {}
        if b.lower() not in CONJUNCOES and not b[0].isupper():
            for forma in (a + b, f"{a}-{b}"):
                key = vocab.strings.add(forma.lower())
                if key in vocab.vectors:
                    linhas[forma] = vocab.vectors.find(key=key)
        forma = min(linhas, key=linhas.get) if linhas else m.group()
        if contagem is not None:
            contagem["deixar" if not linhas else "restaurar hífen" if "-" in forma else "juntar"] += 1
        return forma
    return RE_HIFEN.sub(decidir, texto)


RE_TERMO = re.compile(r"[\w-]+")


def _letras(texto):
    """Conta as letras de um texto, sem contar 'º' e 'ª'.
    Usada pelo termos_do_doc para deitar fora os tokens com menos de 2 letras."""
    return sum(c.isalpha() and c not in "ºª" for c in texto)


def termos_do_doc(doc):
    """Devolve três listas alinhadas (termos, lemas, classes gramaticais) de um documento já passado pelo spaCy.
    Usada pelo processar. Fica cada token com >= 2 letras ('bem-estar', 'covid-19'); os clíticos separam-se
    como no lema ('pretende-se' -> 'pretende' 'se'); as classes servem aos tópicos (só nomes e adjetivos)."""
    termos, lemas, classes = [], [], []
    for t in doc:
        if t.like_url or t.like_email or not RE_TERMO.fullmatch(t.text) or _letras(t.text) < 2:
            continue
        lema = t.lemma_.lower()
        partes, partes_lema = t.lower_.split("-"), lema.split()
        if "-" in t.text and len(partes_lema) > 1 and len(partes) == len(partes_lema):
            termos += partes
            lemas += partes_lema
            classes += [t.pos_] * len(partes)
        else:
            termos.append(t.lower_)
            lemas.append(lema.replace(" ", "_"))     # contração: 'no' -> 'em_o'
            classes.append(t.pos_)
    return termos, lemas, classes


def carregar_spacy():
    """Carrega o modelo do spaCy (pt_core_news_lg) sem o parser e o NER, que o pré-processamento não usa.
    Usada pelo cache_dev, pelo cache_dev_sem_limpeza, pelos embeddings (léxico do hífen), pela avaliação
    final e pela demo."""
    return spacy.load(MODELO, disable=["parser", "ner"])


def processar(df, nlp, contagem=None, campos=CAMPOS):
    """Parte sem estado do pré-processamento (NFC, hífen partido, spaCy), campo a campo: devolve um DataFrame com
    o id e, por campo, os termos, os lemas e as classes (separados por espaços). Usada pelo cache_dev, pelo
    cache_dev_sem_limpeza e pela avaliação final (teste); `contagem` recebe as decisões do hífen no resumo."""
    out = {"id": df["id"].tolist()}
    for campo in campos:
        textos = [reparar_hifen(unicodedata.normalize("NFC", t or ""), nlp.vocab,
                                contagem if campo == "resumo_pt" else None) for t in df[campo]]
        termos, lemas, classes = [], [], []
        for doc in nlp.pipe(textos, batch_size=64):
            t, l, c = termos_do_doc(doc)
            termos.append(" ".join(t))
            lemas.append(" ".join(l))
            classes.append(" ".join(c))
        out[f"{campo}_termos"], out[f"{campo}_lemas"], out[f"{campo}_classes"] = termos, lemas, classes
    return pd.DataFrame(out)


def _assinatura(df):
    """Calcula a assinatura da cache do dev: o modelo do spaCy e a sua versão, VERSAO e um hash dos textos.
    Usada pelo cache_dev e pelo cache_dev_sem_limpeza para recusar uma cache feita com outros textos ou modelo."""
    h = hashlib.sha1()
    for row in df[["id"] + CAMPOS].itertuples(index=False):
        h.update("\x00".join(str(x or "") for x in row).encode("utf-8"))
    return {"modelo": MODELO, "versao_modelo": spacy.util.get_package_version(MODELO),
            "versao": VERSAO, "textos_sha1": h.hexdigest()}


def cache_dev():
    """Devolve (dev, cache, info): o dev e os seus termos, lemas e classes, guardados em data/interim/ e
    recalculados só se os textos, o modelo ou VERSAO mudarem (~8 min). Usada por quase todo o pipeline:
    representações, ablação, tópicos, reprodução e o main() deste script."""
    dev = load_dev()
    assinatura = _assinatura(dev)
    if CACHE.exists() and CACHE_INFO.exists():
        info = json.loads(CACHE_INFO.read_text(encoding="utf-8"))
        if {k: info.get(k) for k in assinatura} == assinatura:
            return dev, pd.read_parquet(CACHE), info
    print(f"a processar {len(dev)} documentos do dev com o spaCy ({MODELO}); ~8 min em CPU")
    contagem, t0 = collections.Counter(), time.time()
    cache = processar(dev, carregar_spacy(), contagem)
    info = {**assinatura, "tempo_s": round(time.time() - t0, 1), "hifen_resumo": dict(contagem)}
    assert cache["id"].tolist() == dev["id"].tolist()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache.to_parquet(CACHE, index=False)
    CACHE_INFO.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dev, cache, info


CACHE_SEM_LIMPEZA = Path("data/interim/preprocess_dev_sem_limpeza.parquet")


def cache_dev_sem_limpeza():
    """Igual ao cache_dev, mas com o resumo SEM a remoção das menções à escola e ao curso.
    Usada só pela ablação, para medir a fuga; só os resumos que a limpeza alterou passam pelo spaCy."""
    dev, cache, _ = cache_dev()
    bruto = load_dev(sem_limpeza=True)
    assert bruto["id"].tolist() == dev["id"].tolist()
    mudou = (bruto[SEM_LIMPEZA] != bruto["resumo_pt"]).to_numpy()
    assinatura = _assinatura(bruto.assign(resumo_pt=bruto[SEM_LIMPEZA]))
    info_path = CACHE_SEM_LIMPEZA.with_suffix(".json")
    if CACHE_SEM_LIMPEZA.exists() and info_path.exists() and json.loads(info_path.read_text(encoding="utf-8")) == assinatura:
        return pd.read_parquet(CACHE_SEM_LIMPEZA)
    print(f"a processar com o spaCy os {mudou.sum()} resumos do dev que a limpeza alterou")
    sub = processar(pd.DataFrame({"id": bruto.loc[mudou, "id"], "resumo_pt": bruto.loc[mudou, SEM_LIMPEZA]}),
                    carregar_spacy(), campos=["resumo_pt"])
    out = cache.copy()
    for col in ("resumo_pt_termos", "resumo_pt_lemas", "resumo_pt_classes"):
        out.loc[mudou, col] = sub[col].to_numpy()
    out.to_parquet(CACHE_SEM_LIMPEZA, index=False)
    info_path.write_text(json.dumps(assinatura, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- 2. variantes
@lru_cache(maxsize=None)
def stopwords_nltk():
    """Devolve a lista de stopwords do português do NLTK (fica em memória depois da 1.ª chamada).
    Usada pelo termos (variante com stopwords) e pelo main() (nº de stopwords no relatório)."""
    return frozenset(nltk_stopwords.words("portuguese"))


@lru_cache(maxsize=None)
def ao90():
    """Lê a lista fixa src/recursos/ao90.tsv e devolve o dicionário grafia antiga -> grafia AO90.
    Usada pelo termos, pelo ao90_texto e pelo efeito_ao90; fica em memória depois da 1.ª leitura."""
    linhas = AO90_TSV.read_text(encoding="utf-8").splitlines()
    return dict(l.split("\t") for l in linhas if l and not l.startswith(("#", "antiga\t")))


_rslp = RSLPStemmer()


@lru_cache(maxsize=None)
def stem(termo):
    """Reduz um termo ao radical com o stemmer RSLP do NLTK (fica em memória para não repetir contas).
    Usada pelo termos quando forma='stem', a variante comparada na ablação."""
    return _rslp.stem(termo)


def termos(cache, campo="resumo_pt", ao90_on=True, stopwords=True, forma="lema", classes=None):
    """Devolve o texto de cada documento (termos separados por espaços) na variante pedida: com ou sem AO90 e
    stopwords, e forma 'token', 'stem' (RSLP) ou 'lema' (spaCy). É a função que dá o texto aos modelos:
    usada pelas representações, pela ablação, pelos tópicos e pelo preparar (avaliação final e demo)."""
    # Um termo é stopword se a forma do texto estiver na lista do NLTK ou se todas as partes do lema
    # estiverem: assim saem também as contrações que a lista não tem ('deste' -> 'de_este', 'neste' ->
    # 'em_este'). A AO90 aplica-se ao termo e ao lema ('objectivos' -> lema 'objectivo' -> 'objetivo').
    # classes: se for dado (por exemplo {'NOUN', 'ADJ'}), só ficam os termos dessas classes gramaticais.
    mapa = ao90() if ao90_on else {}
    sw = stopwords_nltk() if stopwords else frozenset()
    col_classes = cache[f"{campo}_classes"] if classes else [""] * len(cache)
    out = []
    for ts, ls, cs in zip(cache[f"{campo}_termos"], cache[f"{campo}_lemas"], col_classes):
        ts, ls = ts.split(), ls.split()
        cs = cs.split() if classes else [None] * len(ts)
        doc = []
        for t, l, c in zip(ts, ls, cs):
            if classes and c not in classes:
                continue
            if sw and (t in sw or all(p in sw for p in l.split("_"))):
                continue
            t = mapa.get(t, t)
            doc.append(mapa.get(l, l) if forma == "lema" else stem(t) if forma == "stem" else t)
        out.append(" ".join(doc))
    return out


RE_PALAVRA = re.compile(r"[^\W\d_]+")


def _mesma_caixa(nova, antiga):
    """Copia as maiúsculas da palavra antiga para a nova: 'Objectivo' -> 'Objetivo', 'OBJECTIVO' -> 'OBJETIVO'.
    Usada pelo ao90_texto (função troca), para o texto dos embeddings manter as maiúsculas."""
    if len(antiga) > 1 and antiga.isupper():
        return nova.upper()
    return nova[0].upper() + nova[1:] if antiga[0].isupper() else nova


def ao90_texto(texto):
    """Aplica a lista AO90 a texto corrido (frases completas), mantendo as maiúsculas.
    Usada pelo texto_corrido, que prepara o texto dos embeddings."""
    mapa = ao90()
    def troca(m):
        """Troca uma palavra pela grafia AO90, se estiver na lista; senão devolve-a igual.
        Usada só dentro do ao90_texto, para cada palavra do texto."""
        nova = mapa.get(m.group().lower())
        return _mesma_caixa(nova, m.group()) if nova else m.group()
    return RE_PALAVRA.sub(troca, texto)


def texto_corrido(texto, vocab):
    """Prepara o texto que o modelo de embeddings lê: só NFC, hífen partido e AO90. Não tira stopwords nem
    lematiza, porque o modelo espera frases completas. Usada no cálculo dos embeddings do dev e do teste."""
    return ao90_texto(reparar_hifen(unicodedata.normalize("NFC", texto or ""), vocab))


# ----------------------------------------------------------------------------- lista AO90
RE_CONSOANTE_MUDA = re.compile(r"(?<=[aeiouáéíóúâêô])([cp])(?=[cçt])")   # obje(c)tivo, ó(p)timo
# Revisto à mão a partir dos candidatos do dev (6 nov). Não se mapeiam:
NAO_AO90 = {
    # a consoante lê-se no PT-PT; a forma sem ela é a do Brasil
    "contacto", "contactos", "contactar", "contactado", "contactados", "facto", "factos", "pacto",
    "impacto", "impactos", "secção", "secções", "subsecção", "intelectual", "intelectuais",
    "artefacto", "artefactos",
    # a forma sem a consoante é outra palavra
    "apto", "aptos", "apta", "aptas", "rapto", "opta", "bacteria",
    # palavras em inglês
    "electronic", "effectiveness", "manufacturing",
}
# Também ficam: as siglas (<= 4 letras, como 'ect' e 'ipcc', exceto 'acto') e a família 'caracter…',
# que tem dupla grafia válida no PT-PT e não muda ao longo dos anos.


def construir_ao90(dev):
    """Constrói os pares (grafia antiga, grafia AO90) a partir dos resumos do dev, comparando a frequência das
    duas formas e a sua evolução entre 2012–14 e 2021–25. Usada pelo escrever_ao90 (opção --ao90); o
    resultado foi revisto à mão e fica fixo em src/recursos/ao90.tsv."""
    # Entra um par quando as duas formas aparecem pelo menos 3 vezes e a nova é mais frequente ou a quota
    # da antiga desce entre 2012–14 e 2021–25 (>= 0,05). Juntam-se as grafias de PRE_AO90
    # (src/dados/characterize.py). Tira-se NAO_AO90.
    from src.dados.characterize import PRE_AO90
    palavra = re.compile(r"[^\W\d_]+")
    total, cedo, tarde = collections.Counter(), collections.Counter(), collections.Counter()
    for texto, ano in zip(dev["resumo_pt"], dev["ano"]):
        ws = palavra.findall(texto.lower())
        total.update(ws)
        if ano <= 2014:
            cedo.update(ws)
        elif ano >= 2021:
            tarde.update(ws)

    def quota(c, a, n):
        """Calcula a quota da grafia antiga `a` no total das duas grafias (`a` e a nova `n`), num contador `c`.
        Usada só dentro do construir_ao90, para ver se a grafia antiga desce ao longo dos anos."""
        return c[a] / max(1, c[a] + c[n])

    pares = {}
    for w in list(total) + PRE_AO90:
        if w in NAO_AO90 or w.startswith("caracter") or (len(w) <= 4 and w != "acto"):
            continue
        for m in RE_CONSOANTE_MUDA.finditer(w):
            novo = w[:m.start()] + w[m.end():]
            forte = total[w] >= 3 and total[novo] >= 3 and (
                total[novo] > total[w] or quota(cedo, w, novo) - quota(tarde, w, novo) >= 0.05)
            if forte or w in PRE_AO90:
                pares[w] = novo
                break
    return dict(sorted(pares.items()))


def escrever_ao90(dev):
    """Grava em src/recursos/ao90.tsv a lista AO90 construída pelo construir_ao90.
    Chamada pelo main() com a opção --ao90; correu para criar a lista, que depois ficou fixa."""
    pares = construir_ao90(dev)
    AO90_TSV.parent.mkdir(parents=True, exist_ok=True)
    with AO90_TSV.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Gerado por python -m src.preprocessamento.preprocess --ao90 a partir do dev (ver construir_ao90).\n")
        f.write("antiga\tnova\n")
        f.writelines(f"{a}\t{n}\n" for a, n in pares.items())
    print(f"{AO90_TSV}: {len(pares)} pares")


# ----------------------------------------------------------------------------- relatório (dev)
def _conta(docs):
    """Conta os tokens, o tamanho do vocabulário e os hapax (termos que aparecem 1 vez) de uma lista de textos.
    Usada pelo tabela_vocabulario, para cada etapa do pré-processamento."""
    c = collections.Counter(t for d in docs for t in d.split())
    return {"tokens": sum(c.values()), "vocabulario": len(c), "hapax": sum(v == 1 for v in c.values())}


def tabela_vocabulario(dev, cache):
    """Mede o tamanho do vocabulário dos resumos do dev etapa a etapa (tokenização, AO90, stopwords, stemming
    ou lematização). Chamada pelo main(), que grava o vocabulario_por_etapa.csv."""
    etapas = [
        ("texto separado por espaços", dev["resumo_pt"].tolist()),
        ("tokenização spaCy, minúsculas, >= 2 letras", cache["resumo_pt_termos"].tolist()),
        ("+ normalização AO90", termos(cache, ao90_on=True, stopwords=False, forma="token")),
        ("+ stopwords NLTK", termos(cache, ao90_on=True, stopwords=True, forma="token")),
        ("+ stemming RSLP", termos(cache, ao90_on=True, stopwords=True, forma="stem")),
        ("+ lematização spaCy (em vez do stemming)", termos(cache, ao90_on=True, stopwords=True, forma="lema")),
    ]
    t = pd.DataFrame([{"etapa": nome, **_conta(docs)} for nome, docs in etapas])
    t["vocabulario_vs_anterior_%"] = (100 * t["vocabulario"].pct_change()).round(1)
    t.loc[5, "vocabulario_vs_anterior_%"] = round(100 * (t.loc[5, "vocabulario"] / t.loc[3, "vocabulario"] - 1), 1)
    return t


def frequencia_documental(cache, top=40):
    """Lista os lemas presentes em mais documentos do dev (depois de AO90 e stopwords): candidatos a stopwords
    de domínio. Chamada pelo main(); só descreve, porque nos modelos o corte faz-se com o max_df dentro da CV."""
    docs = termos(cache, ao90_on=True, stopwords=True, forma="lema")
    df_ = collections.Counter(t for d in docs for t in set(d.split()))
    out = pd.DataFrame(df_.most_common(top), columns=["lema", "documentos"])
    out["%_documentos"] = (100 * out["documentos"] / len(docs)).round(1)
    limiares = {f"lemas_em_mais_de_{p}%_dos_documentos": sum(v > p / 100 * len(docs) for v in df_.values())
                for p in (50, 30, 20, 10)}
    return out, limiares


def efeito_ao90(cache):
    """Mede o efeito da lista AO90 nos resumos do dev: quantas substituições, em quantos resumos e as mais
    frequentes. Chamada pelo main(), para o preprocessamento.json."""
    mapa = ao90()
    subst = collections.Counter(t for d in cache["resumo_pt_termos"] for t in d.split() if t in mapa)
    docs = sum(any(t in mapa for t in d.split()) for d in cache["resumo_pt_termos"])
    return {"pares_na_lista": len(mapa), "substituicoes_nos_resumos": sum(subst.values()),
            "resumos_com_substituicoes": docs, "resumos_com_substituicoes_%": round(100 * docs / len(cache), 1),
            "mais_frequentes": dict(subst.most_common(15))}


def exemplos(dev, cache, seed, n=3):
    """Escreve exemplos de antes/depois do pré-processamento (token, stem e lema) para leitura humana.
    Chamada pelo main(); usa só excertos do dev e grava-os em data/interim/, fora do git."""
    idx = dev.sample(n, random_state=seed).index
    variantes = {f: termos(cache.loc[idx], ao90_on=True, stopwords=True, forma=f) for f in ("token", "stem", "lema")}
    with EXEMPLOS.open("w", encoding="utf-8") as f:
        for k, i in enumerate(idx):
            f.write(f"## {dev.at[i, 'id']}\n\n**texto:** {dev.at[i, 'resumo_pt'][:400]}…\n\n")
            f.write(f"**termos:** {' '.join(cache.at[i, 'resumo_pt_termos'].split()[:45])}\n\n")
            for nome, v in variantes.items():
                f.write(f"**{nome} (AO90 + stopwords):** {' '.join(v[k].split()[:35])}\n\n")


def main():
    """Ponto de entrada (python -m src.preprocessamento.preprocess [--ao90]): cria ou valida a cache do dev
    e grava em results/preprocessamento/ o vocabulário por etapa, a frequência documental e o efeito do
    hífen e da AO90. Com --ao90 só regenera a lista AO90."""
    ap = argparse.ArgumentParser(description="Pré-processamento (F4)")
    ap.add_argument("--ao90", action="store_true", help="regenera src/recursos/ao90.tsv a partir do dev")
    args = ap.parse_args()
    if args.ao90:
        escrever_ao90(load_dev())
        return

    seed = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))["seed"]
    dev, cache, info = cache_dev()
    print(f"cache: {CACHE} ({len(cache)} documentos; spaCy {info['tempo_s']} s)")
    OUT.mkdir(parents=True, exist_ok=True)
    vocab = tabela_vocabulario(dev, cache)
    vocab.to_csv(OUT / "vocabulario_por_etapa.csv", index=False)
    top, limiares = frequencia_documental(cache)
    top.to_csv(OUT / "frequencia_documental_top40.csv", index=False)
    resumo = {"documentos_dev": len(dev), "modelo_spacy": f"{info['modelo']} {info['versao_modelo']}",
              "tempo_spacy_s": info["tempo_s"], "hifen_partido_no_resumo": info["hifen_resumo"],
              "ao90": efeito_ao90(cache), "stopwords_nltk": len(stopwords_nltk()), **limiares}
    (OUT / "preprocessamento.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    exemplos(dev, cache, seed)
    print(f"\n{vocab.to_string(index=False)}\n\n{json.dumps(resumo, ensure_ascii=False, indent=1)}")
    print(f"\ntop 15 por frequência documental:\n{top.head(15).to_string(index=False)}")
    print(f"\nresultados em {OUT}/; exemplos em {EXEMPLOS}")


if __name__ == "__main__":
    main()
