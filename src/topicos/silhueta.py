"""Silhueta do modelo final dos tópicos (BERTopic, k = 15), por tópico e em dois espaços.

Não ajusta nenhum modelo: usa o UMAP + KMeans guardados em data/interim/demo/ (src/apresentacao/demo.py),
que, quando foram criados, deram os mesmos grupos da F7. Ajustar o UMAP de novo noutro PC dá outros
grupos, por isso medir a cache é a única forma de medir o modelo que o grupo rotulou.
Só lê o dev.

Duas silhuetas:
- **espaço original** (embeddings de 384 dimensões, cosseno): a que está em results/topicos/selecao_k.csv
  e a que se reporta como principal. Mede se os grupos fazem sentido no espaço do texto;
- **espaço do UMAP** (5 dimensões, euclidiana): o espaço onde o KMeans agrupou. É otimista, porque o
  UMAP aproxima os vizinhos e o KMeans foi otimizado aí. Só serve de comparação.

Por tópico: média, mediana e % de documentos com silhueta negativa (mais perto, em média, de outro
tópico do que do seu) e o tópico vizinho mais frequente desses documentos.

Gera results/topicos/silhueta/ (não mexe em nenhum ficheiro que já exista em results/).

Uso: python -m src.topicos.silhueta
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import silhouette_samples, silhouette_score

from src.preprocessamento.features import embeddings_dev

CACHE = Path("data/interim/demo")


def vizinho_mais_proximo(E, labels, k):
    """Para cada documento, encontra o tópico (que não o seu) com menor distância de cosseno média; com vetores
    normalizados, a distância média a um grupo é 1 − x·(soma do grupo)/n. Usada pelo main(), para dizer
    de que tópico estão mais perto os documentos com silhueta negativa."""
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    somas = np.stack([En[labels == c].sum(0) for c in range(k)])
    n = np.bincount(labels, minlength=k)
    dist = 1 - (En @ somas.T) / n
    dist[np.arange(len(E)), labels] = np.inf          # o próprio tópico não conta
    return dist.argmin(1)


def main():
    """Ponto de entrada (python -m src.topicos.silhueta): mede a silhueta do modelo final dos tópicos (a cache da
    demo, que reproduz a F7) no espaço original e no do UMAP, por tópico, e grava results/topicos/silhueta/."""
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    escolha, seed = cfg["topicos"]["escolha"], cfg["seed"]
    k = escolha["k"]
    final_dir = Path(cfg["topicos"]["saida"]) / f"final_{escolha['modelo']}_k{k}"
    out = Path(cfg["topicos"]["saida"]) / "silhueta"

    dev, E = embeddings_dev(cfg)
    umap, kmeans = joblib.load(CACHE / f"topicos_{escolha['modelo']}_k{k}.joblib")
    labels, reduzido = kmeans.labels_, umap.embedding_
    topicos = pd.read_csv(final_dir / "topicos.csv")

    # a cache tem de ser o modelo da F7, sobre estes documentos e por esta ordem
    assert len(labels) == len(E) == len(dev) == len(reduzido), "cache de tópicos com outro nº de documentos"
    assert np.bincount(labels, minlength=k).tolist() == topicos["n_docs"].tolist(), \
        "a cache não reproduz os grupos da F7"
    assert (kmeans.predict(reduzido) == labels).all()
    print(f"{len(E)} documentos do dev, {k} tópicos; nº por tópico igual ao da F7", flush=True)

    # verificação: a mesma amostra e a mesma conta do --selecao têm de dar o valor de selecao_k.csv
    rng = np.random.default_rng(seed)
    amostra = rng.choice(len(E), size=min(cfg["topicos"]["silhueta_amostra"], len(E)), replace=False)
    s_amostra = silhouette_score(E[amostra], labels[amostra], metric="cosine")
    selecao = pd.read_csv(Path(cfg["topicos"]["saida"]) / "selecao_k.csv")
    s_selecao = selecao.query("modelo.str.startswith('BERTopic') and k == @k", engine="python")["silhueta"].item()
    print(f"silhueta na amostra do --selecao: {s_amostra:.4f} (selecao_k.csv: {s_selecao:.4f})", flush=True)

    s_orig = silhouette_samples(E, labels, metric="cosine")
    s_umap = silhouette_samples(reduzido, labels, metric="euclidean")
    viz = vizinho_mais_proximo(E, labels, k)

    # Porque é que a silhueta original é baixa: com vetores normalizados, a similaridade de cosseno
    # média entre dois documentos quaisquer é |média|² (incluindo cada documento consigo próprio).
    # Se for alta, os embeddings estão todos num cone estreito e as distâncias ficam parecidas.
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    g = En.mean(0)
    sim_media_pares = (len(E) ** 2 * float(g @ g) - len(E)) / (len(E) * (len(E) - 1))
    g_dir = g / np.linalg.norm(g)

    linhas = []
    for c in range(k):
        m = labels == c
        neg = m & (s_orig < 0)
        viz_c = np.bincount(viz[neg], minlength=k)
        centro = En[m].mean(0)
        linhas.append({
            "topico": c, "rotulo": topicos.loc[c, "rotulo"], "n_docs": int(m.sum()),
            "silhueta_original_media": s_orig[m].mean(), "silhueta_original_mediana": np.median(s_orig[m]),
            "pct_negativa_original": 100 * neg.sum() / m.sum(),
            "vizinho_dos_negativos": int(viz_c.argmax()) if neg.any() else -1,
            "pct_negativos_para_esse_vizinho": 100 * viz_c.max() / neg.sum() if neg.any() else 0.0,
            "silhueta_umap_media": s_umap[m].mean(),
            # compacidade: norma do centro dos vetores normalizados (1 = todos iguais)
            "norma_do_centro": np.linalg.norm(centro),
            # quão perto o tópico está do centro de todo o corpus (um tópico central é vizinho de muitos)
            "cosseno_centro_global": centro @ g_dir / np.linalg.norm(centro),
            "coerencia_cv": topicos.loc[c, "coerencia_cv"]})
    tabela = pd.DataFrame(linhas)

    resumo = {
        "modelo": f"{escolha['modelo']} k={k} (cache {CACHE.as_posix()})",
        "documentos": len(E),
        "similaridade_cosseno_media_entre_pares": round(sim_media_pares, 4),
        "silhueta_original_cosseno": {"todos": round(float(s_orig.mean()), 4),
                                      "amostra_do_selecao": round(float(s_amostra), 4),
                                      "selecao_k_csv": s_selecao,
                                      "pct_documentos_negativos": round(100 * float((s_orig < 0).mean()), 1)},
        "silhueta_umap_euclidiana": {"todos": round(float(s_umap.mean()), 4),
                                     "pct_documentos_negativos": round(100 * float((s_umap < 0).mean()), 1),
                                     "nota": "otimista: espaço onde o KMeans agrupou"},
        "correlacao_spearman_silhueta_coerencia_por_topico":
            round(float(tabela["silhueta_original_media"].corr(tabela["coerencia_cv"], method="spearman")), 3),
    }
    out.mkdir(parents=True, exist_ok=True)
    tabela.round(4).to_csv(out / "silhueta_por_topico.csv", index=False)
    (out / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(tabela.sort_values("silhueta_original_media", ascending=False).round(3).to_string(index=False))
    print(json.dumps(resumo, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
