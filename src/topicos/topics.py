"""Tarefa não supervisionada: tópicos e a sua evolução no tempo (fase F7 do PLANO.md).

Só usa o desenvolvimento (15 312 resumos); o teste não se abre. Dois modelos:
- LDA (gensim) sobre os lemas (com a AO90) de nomes, nomes próprios e adjetivos, sem as stopwords
  do NLTK. As palavras em mais de topicos.no_above dos resumos ('estudo', 'resultado', …) fazem o
  papel das stopwords de domínio e ficam listadas em results/topicos/palavras_frequentes.csv;
- BERTopic sobre os embeddings da F5: UMAP calculado uma vez, KMeans com k grupos e c-TF-IDF sobre o
  mesmo vocabulário do LDA, para as palavras dos dois modelos serem comparáveis.

Etapa 1 (`--selecao`): para cada k, a coerência das palavras (C_V e NPMI, Röder et al. 2015), a
silhueta dos grupos (só no BERTopic/KMeans) e a concordância com as escolas (NMI). O número de
tópicos escolhe-se com estes números e com a leitura dos tópicos (o enunciado pede as duas coisas).

Etapa 2 (`--final`, com topicos.escolha no config.yaml): tópicos com palavras e 3 resumos
representativos, proporção de cada tópico por ano (normalizada pelo volume do ano), tendências
(Mann-Kendall + inclinação de Sen, q-valores de Benjamini-Hochberg), com e sem relatórios de estágio,
e tópicos × escolas. Os rótulos dos tópicos ficam por preencher: são decididos pelo grupo.

Uso (a partir da raiz do repositório):
    python -m src.topicos.topics --selecao
    python -m src.topicos.topics --final
"""
import argparse
import json
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

from src.preprocessamento.features import embeddings_dev
from src.preprocessamento.preprocess import cache_dev, termos

ROTULOS = Path("annotations/topicos_rotulos_final.csv")   # rótulos finais (decididos pelo grupo)


def _config():
    """Lê e devolve o config.yaml como dicionário.
    Usada pelo main()."""
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def topic_docs(cache, classes):
    """Prepara os documentos dos tópicos: lemas com >= 3 letras das classes `classes` (nomes, nomes próprios,
    adjetivos), com a AO90 e sem stopwords, como na classificação (preprocess.termos), e sem as contrações
    ('em_o'). Usada pelo prepare."""
    return [[w for w in d.split() if len(w) >= 3 and "_" not in w]
            for d in termos(cache, forma="lema", ao90_on=True, stopwords=True, classes=classes)]


def coherence(topics, texts, dictionary):
    """Calcula a coerência C_V e NPMI das 10 palavras de cada tópico (média sobre os tópicos), com o gensim.
    Usada pelo selection, para comparar os modelos e os valores de k."""
    out = {}
    for measure in ("c_v", "c_npmi"):
        cm = CoherenceModel(topics=topics, texts=texts, dictionary=dictionary, coherence=measure, topn=10,
                            processes=1)
        out[measure] = cm.get_coherence()
    return out


def lda_topics(model, k, topn=10):
    """Devolve as `topn` palavras mais prováveis de cada tópico de um modelo LDA.
    Usada pelo selection e pelo final."""
    return [[w for w, _ in model.show_topic(i, topn=topn)] for i in range(k)]


def ctfidf_topics(labels, docs, k, topn=10):
    """Encontra as palavras de cada grupo pelo c-TF-IDF do BERTopic (Grootendorst 2022): junta os documentos de
    cada grupo num só e escolhe as palavras que mais o distinguem dos outros. Usada pelo selection e pelo final."""
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    joined = [" ".join(w for i in np.flatnonzero(labels == c) for w in docs[i]) for c in range(k)]
    cv = CountVectorizer(token_pattern=r"\S+", lowercase=False)
    X = ClassTfidfTransformer().fit_transform(cv.fit_transform(joined))
    vocab = np.array(cv.get_feature_names_out())
    return [vocab[np.argsort(-X[c].toarray().ravel())[:topn]].tolist() for c in range(k)]


def prepare(cfg):
    """Prepara os dados dos tópicos: dev, embeddings, documentos (listas de lemas), dicionário e corpus BoW.
    Tira as palavras em mais de no_above dos resumos (ficam em palavras_frequentes.csv), para os dois modelos
    usarem o mesmo vocabulário. Usada pelo selection e pelo final."""
    t = cfg["topicos"]
    dev, cache, _ = cache_dev()
    dev_e, E = embeddings_dev(cfg)
    assert cache["id"].tolist() == dev["id"].tolist() == dev_e["id"].tolist(), "caches desalinhadas com o dev"
    docs = topic_docs(cache, set(t["classes"]))
    dictionary = Dictionary(docs)
    # As palavras em mais de no_above dos resumos saem: ficam registadas, para o artigo.
    df = pd.Series({dictionary[i]: n / len(docs) for i, n in dictionary.dfs.items()})
    frequentes = df[df > t["no_above"]].sort_values(ascending=False)
    Path(t["saida"]).mkdir(parents=True, exist_ok=True)
    frequentes.round(4).rename("frequencia_documental").rename_axis("lema").to_csv(
        Path(t["saida"]) / "palavras_frequentes.csv")
    dictionary.filter_extremes(no_below=t["no_below"], no_above=t["no_above"], keep_n=None)
    docs = [[w for w in d if w in dictionary.token2id] for d in docs]  # o mesmo vocabulário nos dois modelos
    corpus = [dictionary.doc2bow(d) for d in docs]
    print(f"vocabulário: {len(dictionary)} lemas; {np.mean([len(d) for d in docs]):.0f} palavras por resumo", flush=True)
    return dev, E, docs, dictionary, corpus


def umap_reduce(E, cfg):
    """Reduz os embeddings com o UMAP (dimensões e vizinhos do config.yaml, cosseno, semente fixa) antes do KMeans.
    Usada pelo selection e pelo final (BERTopic) e pelo custo, que mede o seu tempo."""
    from umap import UMAP
    u = cfg["topicos"]["umap"]
    return UMAP(n_neighbors=u["vizinhos"], n_components=u["dimensoes"], metric="cosine",
                random_state=cfg["seed"]).fit_transform(E)


def fit_lda(corpus, dictionary, k, cfg):
    """Ajusta um modelo LDA (gensim) com k tópicos sobre o corpus BoW, com os parâmetros e a semente do config.yaml.
    Usada pelo selection e pelo final (quando o modelo escolhido é o LDA)."""
    p = cfg["topicos"]["lda"]
    return LdaModel(corpus, id2word=dictionary, num_topics=k, passes=p["passes"], iterations=p["iterations"],
                    chunksize=p["chunksize"], random_state=cfg["seed"])


def lda_theta(model, corpus, k):
    """Devolve a matriz documento × tópico do LDA: a mistura de tópicos de cada resumo, que soma 1.
    Usada pelo selection (NMI com as escolas) e pelo final."""
    theta = np.zeros((len(corpus), k))
    for i, bow in enumerate(corpus):
        for j, p in model.get_document_topics(bow, minimum_probability=0):
            theta[i, j] = p
    return theta


def selection(cfg):
    """Etapa 1 (--selecao): para cada k da lista, ajusta o LDA e o BERTopic (UMAP + KMeans) e mede a coerência,
    a silhueta e a NMI com as escolas. Chamada pelo main(); grava o selecao_k.csv, que ajudou o grupo a
    escolher o modelo e o k."""
    t, seed = cfg["topicos"], cfg["seed"]
    out = Path(t["saida"])
    out.mkdir(parents=True, exist_ok=True)
    dev, E, docs, dictionary, corpus = prepare(cfg)
    y = dev["escola"].to_numpy()
    t0 = time.time()
    reduced = umap_reduce(E, cfg)
    umap_s = time.time() - t0
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(E), size=min(t["silhueta_amostra"], len(E)), replace=False)

    rows, words = [], {}
    for k in t["k"]:
        t0 = time.time()
        lda = fit_lda(corpus, dictionary, k, cfg)
        fit_s = time.time() - t0
        theta = lda_theta(lda, corpus, k)
        top = lda_topics(lda, k)
        words[f"lda k={k}"] = top
        rows.append({"modelo": "LDA", "k": k, **coherence(top, docs, dictionary), "silhueta": np.nan,
                     "nmi_escola": normalized_mutual_info_score(y, theta.argmax(1)), "treino_s": round(fit_s)})
        print(f"LDA k={k}: {rows[-1]}", flush=True)

        t0 = time.time()
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(reduced)
        fit_s = time.time() - t0 + umap_s
        top = ctfidf_topics(labels, docs, k)
        words[f"bertopic k={k}"] = top
        rows.append({"modelo": "BERTopic (UMAP + KMeans)", "k": k, **coherence(top, docs, dictionary),
                     "silhueta": silhouette_score(E[sample], labels[sample], metric="cosine"),
                     "nmi_escola": normalized_mutual_info_score(y, labels), "treino_s": round(fit_s)})
        print(f"BERTopic k={k}: {rows[-1]}", flush=True)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "selecao_k.csv", index=False)
    (out / "selecao_palavras.json").write_text(json.dumps(words, ensure_ascii=False, indent=1) + "\n",
                                               encoding="utf-8")
    print(f"\n{table.round(3).to_string(index=False)}")


# ---------- etapa 2: modelo final ----------

def bh_fdr(p):
    """Calcula os q-valores de Benjamini-Hochberg (correção FDR), porque se testam vários tópicos ao mesmo tempo.
    Usada pelo trends; uma tendência conta como significativa com q < 0,05."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def yearly_shares(W, years):
    """Calcula a proporção de cada tópico em cada ano: a média das linhas de W (pesos por documento) por ano, o
    que normaliza pelo nº de documentos de cada ano. Usada pelo final, com e sem os relatórios de estágio."""
    df = pd.DataFrame(W)
    df["ano"] = years
    return df.groupby("ano").mean()


def trends(shares):
    """Testa a tendência de cada tópico ao longo dos anos (Mann-Kendall), com a inclinação de Sen e os q-valores
    FDR. Usada pelo final, com e sem os relatórios de estágio."""
    import pymannkendall as mk
    rows = []
    for t in shares.columns:
        r = mk.original_test(shares[t].to_numpy())
        rows.append({"topico": t, "tendencia": r.trend, "p": r.p,
                     "sen_pp_por_ano": 100 * r.slope, "proporcao_inicio_%": 100 * shares[t].iloc[0],
                     "proporcao_fim_%": 100 * shares[t].iloc[-1]})
    out = pd.DataFrame(rows)
    out["q_fdr"] = bh_fdr(out["p"])
    out["significativa"] = out["q_fdr"] < 0.05
    return out


BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # skill dataviz, 100→700
INK2, MUTED, GRID, BASE = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def plot_heatmap(shares, names, path):
    """Desenha o mapa de calor tópico × ano (% dos resumos de cada ano em cada tópico) e grava-o em PDF e PNG.
    Usada pelo final."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("azul", BLUES)
    order = shares.mean().sort_values(ascending=False).index
    data = 100 * shares[order].T.to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 0.24 * len(order) + 1.2))
    im = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(shares.index)), shares.index, fontsize=7, color=INK2, rotation=90)
    ax.set_yticks(range(len(order)), [names[t] for t in order], fontsize=7, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("% dos resumos do ano", fontsize=7, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_trends(shares, tr, names, path, n=4):
    """Desenha pequenos múltiplos das tendências: na 1.ª linha os tópicos significativos que mais sobem, na 2.ª os
    que mais descem. Usada pelo final (a figura do artigo é feita pelo src/apresentacao/figuras.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = tr[tr["significativa"]].sort_values("sen_pp_por_ano")
    groups = [list(sig[sig["sen_pp_por_ano"] > 0]["topico"][::-1][:n]),   # a subir
              list(sig[sig["sen_pp_por_ano"] < 0]["topico"][:n])]         # a descer
    groups = [g for g in groups if g]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), n, figsize=(7.2, 1.9 * len(groups)), sharex=True, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for row, g in enumerate(groups):
        for ax, t in zip(axes[row], g):
            ax.set_visible(True)
            s = 100 * shares[t]
            ax.plot(s.index, s.values, color="#2a78d6", linewidth=1.5, marker="o", markersize=3,
                    markeredgecolor="white", markeredgewidth=0.8)
            ax.set_ylim(0, s.max() * 1.25)
            slope = f"{tr.set_index('topico').loc[t, 'sen_pp_por_ano']:+.2f}".replace(".", ",")
            ax.set_title(f"{names[t]}\n{slope} p.p./ano", fontsize=6.5, color=INK2, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(BASE)
            ax.tick_params(labelsize=6, colors=MUTED, labelcolor=INK2, length=2)
    fig.supylabel("% dos resumos do ano", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def final(cfg, model, k):
    """Etapa 2 (--final): ajusta o modelo escolhido (topicos.escolha) e grava os tópicos com os rótulos do grupo,
    os documentos representativos, as proporções por ano, as tendências e os tópicos × escolas.
    Chamada pelo main()."""
    t, seed = cfg["topicos"], cfg["seed"]
    out = Path(t["saida"]) / f"final_{model}_k{k}"
    out.mkdir(parents=True, exist_ok=True)
    dev, E, docs, dictionary, corpus = prepare(cfg)
    y, years = dev["escola"].to_numpy(), dev["ano"].to_numpy()

    if model == "lda":
        lda = fit_lda(corpus, dictionary, k, cfg)
        W = lda_theta(lda, corpus, k)                 # mistura de tópicos de cada resumo
        labels = W.argmax(1)
        top = lda_topics(lda, k)
        rep = [np.argsort(-W[:, c])[:3] for c in range(k)]
    else:
        reduced = umap_reduce(E, cfg)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(reduced)
        W = np.eye(k)[labels]                         # cada resumo pertence a um grupo
        top = ctfidf_topics(labels, docs, k)
        rep = []
        for c in range(k):                            # os 3 mais próximos do centro do grupo (cosseno)
            members = np.flatnonzero(labels == c)
            centre = E[members].mean(0)
            rep.append(members[np.argsort(-(E[members] @ centre))[:3]])

    per_topic = CoherenceModel(topics=top, texts=docs, dictionary=dictionary, coherence="c_v", topn=10,
                               processes=1).get_coherence_per_topic()
    names = {c: f"T{c}: " + ", ".join(top[c][:3]) for c in range(k)}
    rotulos = [""] * k                                # decididos pelo grupo
    if ROTULOS.exists():
        r = pd.read_csv(ROTULOS, dtype=str, keep_default_na=False)
        assert r["topico"].tolist() == [str(c) for c in range(k)] and \
            r["palavras"].tolist() == [", ".join(w) for w in top], "os rótulos são de outro modelo de tópicos"
        rotulos = r["rotulo_final"].tolist()
        names = {c: f"T{c}: {rotulos[c]}" for c in range(k)}
    table = pd.DataFrame({
        "topico": range(k), "rotulo": rotulos,
        "n_docs": np.bincount(labels, minlength=k), "peso_%": 100 * W.mean(0), "coerencia_cv": per_topic,
        "palavras": [", ".join(w) for w in top],
        **{f"representativo_{i + 1}": [f"{dev['id'].iloc[r[i]]} | {dev['titulo'].iloc[r[i]]}" for r in rep]
           for i in range(3)}})
    table.round(4).to_csv(out / "topicos.csv", index=False)

    no_reports = ~dev["relatorio_estagio"].to_numpy()
    shares = yearly_shares(W, years)
    shares_nr = yearly_shares(W[no_reports], years[no_reports])
    (100 * shares).round(3).to_csv(out / "proporcao_por_ano.csv")
    (100 * shares_nr).round(3).to_csv(out / "proporcao_por_ano_sem_relatorios.csv")
    tr = trends(shares)
    tr_nr = trends(shares_nr)
    tr.merge(tr_nr, on="topico", suffixes=("", "_sem_relatorios")).round(4) \
        .to_csv(out / "tendencias.csv", index=False)

    by_school = pd.crosstab(labels, y, normalize="columns") * 100   # % dos resumos de cada escola em cada tópico
    by_school.round(2).to_csv(out / "topico_x_escola.csv")
    from sklearn.metrics import adjusted_rand_score
    info = {"modelo": model, "k": k, "documentos": len(dev), "coerencia_cv_media": float(np.mean(per_topic)),
            "nmi_escola": normalized_mutual_info_score(y, labels), "ari_escola": adjusted_rand_score(y, labels),
            "tendencias_significativas": int(tr["significativa"].sum()),
            "tendencias_significativas_sem_relatorios": int(tr_nr["significativa"].sum())}
    (out / "resumo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    plot_heatmap(shares, names, out / "mapa_topico_ano")
    plot_trends(shares, tr, names, out / "tendencias")
    pd.set_option("display.width", 200)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(table[["topico", "n_docs", "coerencia_cv", "palavras"]].round(3).to_string(index=False))
    print(tr.merge(tr_nr[["topico", "q_fdr", "sen_pp_por_ano"]], on="topico", suffixes=("", "_sem_rel"))
          .sort_values("sen_pp_por_ano").round(3).to_string(index=False))


def main():
    """Ponto de entrada (python -m src.topicos.topics --selecao | --final): corre a seleção do k ou o modelo final
    lido de topicos.escolha no config.yaml. Só usa o dev."""
    ap = argparse.ArgumentParser(description="Tópicos (só no dev)")
    ap.add_argument("--selecao", action="store_true", help="coerência, silhueta e NMI para cada k")
    ap.add_argument("--final", action="store_true", help="modelo final (topicos.escolha no config.yaml)")
    args = ap.parse_args()
    cfg = _config()
    if args.selecao:
        selection(cfg)
    elif args.final:
        choice = cfg["topicos"].get("escolha") or {}
        if not choice.get("modelo") or not choice.get("k"):
            raise SystemExit("falta escolher o modelo e o k em config.yaml → topicos.escolha (ver results/topicos/selecao_k.csv)")
        final(cfg, choice["modelo"], int(choice["k"]))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
