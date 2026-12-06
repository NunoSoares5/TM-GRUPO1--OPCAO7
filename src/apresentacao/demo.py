"""Demo (apresentação): aplica o pipeline a um documento novo, como pede o enunciado.

Para um resumo em português, mostra:
- a escola prevista pelo modelo principal (LinearSVC sobre TF-IDF, treinado em todo o dev com os
  hiperparâmetros escolhidos), as margens das três escolas mais prováveis e as palavras que mais
  pesaram na decisão;
- o tópico (BERTopic, k = 15, o modelo final da F7), com o rótulo decidido pelo grupo;
- as entidades da extração de informação (regras v2): ORG, LOC, METODO e AMOSTRA.

O texto passa pela mesma limpeza do corpus: as menções à escola, ao departamento e ao curso são
removidas antes de tudo (src/dados/build_corpus.py). Sem isso, o modelo podia acertar só por ler o nome
da escola.

Os recursos que não mudam ficam em cache em data/interim/demo/ (fora do git):
- os nomes a remover, tirados dos dados em bruto como no build_corpus;
- o UMAP + KMeans do modelo final dos tópicos. Na primeira vez, verifica-se que dá os mesmos grupos
  do results/topicos (nº de documentos por tópico).
A primeira corrida demora ~2 min; as seguintes, ~30 s, quase tudo a carregar os modelos.

Uso (a partir da raiz do repositório):
    python -m src.apresentacao.demo resumo.txt
    python -m src.apresentacao.demo --texto "Este trabalho estuda…"
"""
import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.classificacao.avaliacao_final import preparar
from src.dados.build_corpus import (clean_text, course_regexes, degree_names, read_manifest, read_records,
                              strip_label_mentions, unit_names)
from src.classificacao.classify import pipeline_escolhido, representacoes
from src.extracao.extract import extrair_textos
from src.preprocessamento.features import carregar_codificador
from src.preprocessamento.preprocess import carregar_spacy
from src.topicos.topics import ROTULOS

CACHE = Path("data/interim/demo")
TOPICOS = Path("results/topicos")


# ----------------------------------------------------------------------------- limpeza das menções
def regex_limpeza(cfg):
    """Devolve as regex do build_corpus que tiram as menções à escola, ao departamento e ao curso; os nomes
    saem dos dados em bruto na 1.ª vez e ficam em cache em data/interim/demo/. Usada pelo main(), antes de
    tudo, para o modelo não acertar só por ler o nome da escola."""
    f = CACHE / "limpeza.json"
    if not f.exists():
        print("a ler os nomes de curso dos dados em bruto (só na primeira vez)…", flush=True)
        set_names = json.loads((Path(cfg["harvest"]["raw_dir"]) / "sets.json").read_text(encoding="utf-8"))
        escolas = cfg["corpus"]["escolas"]
        nomes = (set(escolas) | set(escolas.values()) | unit_names(set_names)) - {None}
        manifesto, graus = read_manifest(cfg["harvest"]["manifest"]), set()
        for ident, _, _, campos in read_records(cfg["harvest"]["raw_dir"], cfg["harvest"]["sets"]):
            if ident in manifesto:
                graus |= set(campos.get("thesis.degree.name", []))
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"nomes": sorted(nomes), "cursos": degree_names(graus)}, ensure_ascii=False),
                     encoding="utf-8")
    d = json.loads(f.read_text(encoding="utf-8"))
    re_escolas = re.compile("|".join(re.escape(n) for n in sorted(d["nomes"], key=len, reverse=True)), re.I)
    return re_escolas, course_regexes(d["cursos"])


# ----------------------------------------------------------------------------- tópicos
def modelo_topicos(cfg, E_dev):
    """Devolve o (UMAP, KMeans) do modelo final dos tópicos, ajustado no dev como no src/topicos/topics.py e
    guardado em cache; na 1.ª vez confirma que dá os mesmos grupos da F7. Usada pelo main(); a silhueta lê
    a mesma cache."""
    escolha = cfg["topicos"]["escolha"]
    f = CACHE / f"topicos_{escolha['modelo']}_k{escolha['k']}.joblib"
    if not f.exists():
        print("a ajustar o modelo de tópicos no dev (só na primeira vez, ~1 min)…", flush=True)
        from sklearn.cluster import KMeans
        from umap import UMAP
        u = cfg["topicos"]["umap"]
        umap = UMAP(n_neighbors=u["vizinhos"], n_components=u["dimensoes"], metric="cosine",
                    random_state=cfg["seed"]).fit(E_dev)
        kmeans = KMeans(n_clusters=escolha["k"], n_init=10, random_state=cfg["seed"]).fit(umap.embedding_)
        final = pd.read_csv(TOPICOS / f"final_{escolha['modelo']}_k{escolha['k']}" / "topicos.csv")
        n = np.bincount(kmeans.labels_, minlength=escolha["k"])
        assert n.tolist() == final["n_docs"].tolist(), "o modelo de tópicos não reproduz o da F7"
        CACHE.mkdir(parents=True, exist_ok=True)
        joblib.dump((umap, kmeans), f)
    return joblib.load(f)


# ----------------------------------------------------------------------------- principal
def explicar(pipe, termos, n=8):
    """Devolve a escola prevista pelo LinearSVC, as margens das 3 escolas mais prováveis e os termos que mais
    puxaram para a prevista (peso TF-IDF × coeficiente). Usada pelo main()."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([termos])
    margens = clf.decision_function(x)[0]
    ordem = np.argsort(-margens)
    contrib = x.toarray()[0] * clf.coef_[ordem[0]]
    nomes = vec.get_feature_names_out()
    termos_top = [nomes[i] for i in np.argsort(-contrib)[:n] if contrib[i] > 0]
    return clf.classes_[ordem[0]], [(clf.classes_[i], margens[i]) for i in ordem[:3]], termos_top


def main():
    """Ponto de entrada (python -m src.apresentacao.demo resumo.txt | --texto "..."): limpa o resumo como o corpus
    e mostra a escola prevista (com as margens e os termos que pesaram), o tópico e as entidades da IE.
    É a demonstração da apresentação."""
    ap = argparse.ArgumentParser(description="Aplica o pipeline a um resumo novo")
    ap.add_argument("ficheiro", nargs="?", help="ficheiro de texto com o resumo")
    ap.add_argument("--texto", help="o resumo, diretamente na linha de comandos")
    args = ap.parse_args()
    if bool(args.ficheiro) == bool(args.texto):
        ap.error("dar um ficheiro ou --texto (só um dos dois)")
    original = Path(args.ficheiro).read_text(encoding="utf-8") if args.ficheiro else args.texto
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    texto, n_mencoes = strip_label_mentions(clean_text(original), *regex_limpeza(cfg))
    print("a carregar os modelos…", flush=True)
    dev, Xs = representacoes(cfg)
    pipe = pipeline_escolhido(cfg).fit(Xs["texto"], dev["escola"].to_numpy())
    nlp, codificador = carregar_spacy(), carregar_codificador(cfg["representacoes"]["embeddings"])
    X, _ = preparar(pd.DataFrame({"id": ["novo"], "resumo_pt": [texto]}), cfg, nlp, codificador)
    umap, kmeans = modelo_topicos(cfg, Xs["embeddings"])
    topico = int(kmeans.predict(umap.transform(X["embeddings"]))[0])
    rotulos = pd.read_csv(ROTULOS, dtype=str, keep_default_na=False) if ROTULOS.exists() else None
    entidades = extrair_textos([texto])[0]

    escola, top3, termos_top = explicar(pipe, X["texto"][0])
    print(f"\n=== Documento novo: {len(texto.split())} palavras; "
          f"{n_mencoes} menção(ões) à escola ou ao curso removida(s) antes da análise ===")
    print(f"\nESCOLA PREVISTA: {escola}")
    print("  margens do SVC (não são probabilidades): "
          + " | ".join(f"{e} {m:+.2f}".replace(".", ",") for e, m in top3))
    print(f"  termos que mais pesaram: {', '.join(termos_top)}")
    rotulo = rotulos.loc[topico, "rotulo_final"] if rotulos is not None else "(sem rótulo)"
    palavras = rotulos.loc[topico, "palavras"] if rotulos is not None else ""
    print(f"\nTÓPICO: T{topico} — {rotulo}\n  palavras do tópico: {palavras}")
    ie = Path("results/ie/avaliacao.csv")
    f1 = ""
    if ie.exists():
        t = pd.read_csv(ie).set_index(["correspondencia", "tipo"])
        f1 = f"; F1 exato nos 100 reservados: {t.loc[('exata', 'total'), 'F1']:.2f}".replace(".", ",")
    print(f"\nENTIDADES (regras v2{f1}):")
    for tipo in cfg["ie"]["tipos"]:
        valores = sorted({e["texto"] for e in entidades if e["tipo"] == tipo})
        print(f"  {tipo:<8} {'; '.join(valores) if valores else '—'}")


if __name__ == "__main__":
    main()
