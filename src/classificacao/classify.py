"""Classificação da escola a partir do resumo (fase F6 do PLANO.md): validação cruzada no dev.

- Folds: 5, estratificados pela escola e feitos por grupos de quase-duplicados, como no src/dados/split.py
  (os duplicados ficam no mesmo fold; todas as escolas aparecem em todos os folds).
- Modelos:
  - as baselines (DummyClassifier);
  - Complement NB, Regressão Logística e LinearSVC sobre TF-IDF;
  - a Regressão Logística sobre os embeddings (a representação alternativa; src/preprocessamento/features.py);
  - o LinearSVC sobre TF-IDF + embeddings lado a lado.
  O TF-IDF fica dentro do Pipeline e é ajustado só no treino de cada fold. Os
  embeddings não usam rótulos (sem fine-tuning), por isso são calculados uma vez, antes da CV.
- Afinação: cada combinação da grelha (config.yaml) é avaliada nos mesmos folds e fica a de maior
  F1-macro médio. Esse score é otimista, porque escolhe o melhor nos mesmos dados; o número final
  vem do teste, na avaliação final.
- Além do F1-macro de cada fold: só nas teses, só nos relatórios de estágio e sem as classes
  pequenas (análise de sensibilidade). Num subconjunto, a média só usa as escolas presentes.
- Nunca usa o teste.

Uso (a partir da raiz do repositório):
    python -m src.classificacao.classify      # -> results/classificacao/cv*.csv
"""
import datetime as dt
import itertools
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Memory, Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.classificacao.evaluate import f1_macro
from src.preprocessamento.features import embeddings_dev, textos_dev, tfidf
from src.dados.split import SEM_LIMPEZA

OUT = Path("results/classificacao")
COLUNAS_EMB = r"^e\d+$"          # colunas do embedding na tabela de TF-IDF + embeddings


def folds(df, n_folds, seed):
    """Divide o dev nos folds da CV e devolve [(índices de treino, índices de validação)]. Os grupos de
    quase-duplicados são sorteados por inteiro e estratificados pela escola, como no src/dados/split.py.
    Usada pelo main(), pela ablação e pela avaliação final (ensaio); verifica os invariantes com asserts."""
    grupos = df.groupby("grupo_dup")["escola"].agg(lambda s: s.mode()[0])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for _, val_g in skf.split(grupos.index, grupos.values):
        val = df["grupo_dup"].isin(grupos.index[val_g]).to_numpy()
        out.append((np.flatnonzero(~val), np.flatnonzero(val)))

    validados = np.concatenate([va for _, va in out])
    assert len(validados) == len(df) == len(set(validados)), "cada documento valida exatamente uma vez"
    for tr, va in out:
        assert not set(df["grupo_dup"].iloc[tr]) & set(df["grupo_dup"].iloc[va]), "grupo nos dois lados"
        assert set(df["escola"].iloc[va]) == set(df["escola"]), "escola sem documentos num fold"
    return out


def contagens_por_fold(df, splits):
    """Conta os documentos de cada escola em cada fold, com a percentagem mínima e máxima entre folds.
    Chamada pelo main(), que grava o folds.csv para confirmar que os folds estão equilibrados."""
    c = pd.DataFrame({f"fold {k + 1}": df["escola"].iloc[va].value_counts() for k, (_, va) in enumerate(splits)})
    c["% no fold (mín–máx)"] = [f"{100 * r.min() / r.sum():.1f}–{100 * r.max() / r.sum():.1f}"
                                 for _, r in c.iterrows()]
    return c.sort_values("fold 1", ascending=False)


def modelos(cfg, memoria):
    """Define os 7 modelos como {nome: (pipeline, grelha, representação)}, com a representação 'texto'
    (TF-IDF), 'embeddings' ou 'tfidf_embeddings'. Usada pelo main(), pelo pipeline_escolhido, pela avaliação
    final e pelo custo; as baselines não olham para o texto."""
    seed, c = cfg["seed"], cfg["classificacao"]

    def com_tfidf(clf):
        """Junta o TF-IDF e um classificador num Pipeline, para o TF-IDF ser ajustado só no treino de cada fold.
        Usada só dentro do modelos, para o Complement NB, a Regressão Logística e o LinearSVC."""
        return Pipeline([("tfidf", tfidf(**c["tfidf"])), ("clf", clf)], memory=memoria)

    def com_tfidf_e_embeddings(clf):
        """Pipeline com o TF-IDF do texto e as colunas do embedding lado a lado, seguido de um classificador.
        Usada só dentro do modelos, para o LinearSVC sobre TF-IDF + embeddings."""
        rep = ColumnTransformer([("tfidf", tfidf(**c["tfidf"]), "texto"),
                                 ("emb", "passthrough", make_column_selector(pattern=COLUNAS_EMB))])
        return Pipeline([("rep", rep), ("clf", clf)], memory=memoria)

    grelha = lambda nome: {**c["grelha_tfidf"], **c["grelhas"][nome]}  # noqa: E731
    lr = lambda: LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)  # noqa: E731
    svc = lambda: LinearSVC(class_weight="balanced", random_state=seed)  # noqa: E731
    max_df = c["grelha_tfidf"]["tfidf__max_df"]
    return {
        "baseline_maioritaria": (Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}, "texto"),
        "baseline_estratificada": (Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=seed))]),
                                   {}, "texto"),
        "complement_nb": (com_tfidf(ComplementNB()), grelha("complement_nb"), "texto"),
        "regressao_logistica": (com_tfidf(lr()), grelha("regressao_logistica"), "texto"),
        "linear_svc": (com_tfidf(svc()), grelha("linear_svc"), "texto"),
        "regressao_logistica_embeddings": (Pipeline([("clf", lr())]), c["grelhas"]["regressao_logistica_embeddings"],
                                           "embeddings"),
        "linear_svc_tfidf_embeddings": (com_tfidf_e_embeddings(svc()),
                                        {"rep__tfidf__max_df": max_df, **c["grelhas"]["linear_svc_tfidf_embeddings"]},
                                        "tfidf_embeddings"),
    }


def pipeline_escolhido(cfg, nome=None):
    """Devolve o pipeline do modelo `nome` (por omissão, o modelo principal, classificacao.modelo_analises)
    com os hiperparâmetros escolhidos na CV (classificacao.escolhidos). Usada pela ablação, pelo teste
    temporal e pela demo."""
    nome = nome or cfg["classificacao"]["modelo_analises"]
    pipe = modelos(cfg, None)[nome][0]
    return pipe.set_params(**cfg["classificacao"]["escolhidos"][nome])


def combinacoes(grelha):
    """Expande uma grelha de hiperparâmetros em todas as combinações possíveis (lista de dicionários).
    Usada pelo avaliar, que testa cada combinação nos mesmos folds."""
    chaves = sorted(grelha)
    return [dict(zip(chaves, v)) for v in itertools.product(*(grelha[k] for k in chaves))]


def _linhas(X, idx):
    """Devolve as linhas `idx` de X, seja uma lista de textos, uma matriz ou uma tabela.
    Usada pelo _um_fold, pela avaliação final (ensaio) e pelo custo, para separar o treino da validação."""
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx]
    if isinstance(X, np.ndarray):
        return X[idx]
    return [X[i] for i in idx]


def _um_fold(pipe, X, y, tr, va):
    """Treina o pipeline no treino de um fold e prevê a validação; devolve (previsões, segundos de treino,
    segundos de previsão). Usada pelo avaliar (grelha), pela ablação e pelo teste temporal."""
    t0 = time.perf_counter()
    pipe.fit(_linhas(X, tr), y[tr])
    t1 = time.perf_counter()
    pred = pipe.predict(_linhas(X, va))
    return pred, t1 - t0, time.perf_counter() - t1


def metricas(y, pred, splits, mask_teses, grandes):
    """Calcula a média e o desvio-padrão entre folds do F1-macro, da accuracy e do F1-macro só nas teses, só nos
    relatórios e sem as classes pequenas (`grandes`). Usada pelo avaliar, para cada combinação da grelha."""
    por_fold = []
    for _, va in splits:
        t, r = va[mask_teses[va]], va[~mask_teses[va]]
        por_fold.append({"f1_macro": f1_macro(y[va], pred[va]),
                         "accuracy": accuracy_score(y[va], pred[va]),
                         "f1_macro_so_teses": f1_macro(y[t], pred[t]),
                         "f1_macro_so_relatorios": f1_macro(y[r], pred[r]),
                         "f1_macro_sem_pequenas": f1_macro(y[va], pred[va], grandes)})
    f = pd.DataFrame(por_fold)
    return {f"{k}_{s}": round(getattr(f[k], s)(), 4) for k in f for s in ("mean", "std")}


def avaliar(nome, pipe, grelha, X, y, splits, mask_teses, grandes, n_jobs):
    """Avalia todas as combinações da grelha nos mesmos folds (em paralelo) e escolhe a de maior F1-macro médio.
    Chamada pelo main() para cada modelo; devolve as linhas da grelha, a melhor combinação e as suas
    previsões fora do fold. O score da melhor é otimista, porque se escolhe nos mesmos folds."""
    combos = combinacoes(grelha)
    tarefas = [(c, k) for c in range(len(combos)) for k in range(len(splits))]
    res = Parallel(n_jobs=n_jobs)(delayed(_um_fold)(clone(pipe).set_params(**combos[c]), X, y, *splits[k])
                                  for c, k in tarefas)
    linhas, oof = [], {}
    for c, combo in enumerate(combos):
        pred = np.empty(len(y), dtype=object)
        treino, previsao = [], []
        for (cc, k), (p, t_fit, t_pred) in zip(tarefas, res):
            if cc == c:
                pred[splits[k][1]] = p
                treino.append(t_fit)
                previsao.append(1000 * t_pred / len(splits[k][1]))
        oof[c] = pred
        linhas.append({"modelo": nome, "parametros": json.dumps(combo),
                       **metricas(y, pred, splits, mask_teses, grandes),
                       "tempo_treino_s_por_fold": round(np.mean(treino), 2),
                       "tempo_previsao_s_por_1000_docs": round(np.mean(previsao), 3)})
    melhor = int(np.argmax([l["f1_macro_mean"] for l in linhas]))
    return linhas, linhas[melhor], oof[melhor]


def f1_por_escola(y, pred, splits, escolas):
    """Calcula o F1 de cada escola em cada fold e devolve 'média ± desvio-padrão' por escola.
    Chamada pelo main(), com as previsões fora do fold da melhor combinação de cada modelo."""
    por_fold = [f1_score(y[va], pred[va], labels=escolas, average=None, zero_division=0) for _, va in splits]
    a = np.array(por_fold)
    return pd.Series([f"{m:.3f} ± {s:.3f}" for m, s in zip(a.mean(0), a.std(0, ddof=1))], index=escolas)


def _commit():
    """Devolve o commit atual do git (e se há alterações por fazer commit), para registar nos resultados.
    Usada pelo main() deste script, pela ablação e pelo teste temporal."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        sujo = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + (" (com alterações por fazer commit)" if sujo else "")
    except OSError:
        return None


def juntar_representacoes(textos, E):
    """Junta os termos da F4 e os embeddings num dicionário {representação: X}, pela mesma ordem.
    Usada pelo representacoes (dev) e pela avaliação final (teste), para os dois terem o mesmo formato."""
    tabela = pd.DataFrame(E, columns=[f"e{i}" for i in range(E.shape[1])])
    tabela.insert(0, "texto", textos)
    return {"texto": textos, "embeddings": E, "tfidf_embeddings": tabela}


def representacoes(cfg):
    """Devolve (dev, {representação: X}): as três representações do dev ('texto', 'embeddings',
    'tfidf_embeddings'), pela ordem do dev. Usada pelo main(), pela avaliação final, pela demo e pelo custo."""
    dev, textos = textos_dev(**cfg["classificacao"]["texto"])
    dev_e, E = embeddings_dev(cfg)
    assert dev_e["id"].tolist() == dev["id"].tolist(), "embeddings desalinhados com o dev"
    return dev, juntar_representacoes(textos, E)


def main():
    """Ponto de entrada (python -m src.classificacao.classify): faz a CV dos 7 modelos no dev, com a grelha
    de cada um, e grava em results/classificacao/ a tabela cv.csv, a grelha, o F1 por escola e a matriz
    de confusão do melhor modelo."""
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    dev, Xs = representacoes(cfg)
    assert SEM_LIMPEZA not in dev.columns, "o texto sem limpeza nunca entra no modelo principal"
    dim = Xs["embeddings"].shape[1]
    assert list(Xs["tfidf_embeddings"].columns) == ["texto"] + [f"e{i}" for i in range(dim)], "atributo inesperado"
    assert dev["escola"].notna().all(), "documento sem rótulo"
    y = dev["escola"].to_numpy()
    mask_teses = ~dev["relatorio_estagio"].to_numpy()
    escolas = dev["escola"].value_counts().index.tolist()
    grandes = [e for e in escolas if e not in cfg["classificacao"]["classes_pequenas"]]

    splits = folds(dev, cfg["cv"]["n_folds"], cfg["seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    cont = contagens_por_fold(dev, splits)
    cont.to_csv(OUT / "folds.csv")
    print(f"dev: {len(dev)} documentos, {len(escolas)} escolas; documentos por fold: "
          f"{[len(va) for _, va in splits]}\n{cont.to_string()}\n")

    grelha_toda, principal, por_escola, oofs = [], [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:     # cache do TF-IDF por fold, reutilizada na grelha
        for nome, (pipe, grelha, rep) in modelos(cfg, Memory(tmp, verbose=0)).items():
            t = time.time()
            linhas, melhor, oof = avaliar(nome, pipe, grelha, Xs[rep], y, splits, mask_teses, grandes,
                                          cfg["cv"]["n_jobs"])
            grelha_toda += [{**l, "representacao": rep} for l in linhas]
            principal.append({"modelo": nome, "representacao": rep, **{k: v for k, v in melhor.items() if k != "modelo"}})
            por_escola[nome] = f1_por_escola(y, oof, splits, escolas)
            oofs[nome] = oof
            print(f"{nome:<32} F1-macro {melhor['f1_macro_mean']:.3f} ± {melhor['f1_macro_std']:.3f}  "
                  f"accuracy {melhor['accuracy_mean']:.3f}  só teses {melhor['f1_macro_so_teses_mean']:.3f}  "
                  f"só relatórios {melhor['f1_macro_so_relatorios_mean']:.3f}  {melhor['parametros']}  "
                  f"({len(linhas)} combinações, {time.time() - t:.0f} s)", flush=True)

    tabela = pd.DataFrame(principal)
    tabela.to_csv(OUT / "cv.csv", index=False)
    pd.DataFrame(grelha_toda).to_csv(OUT / "cv_grelha.csv", index=False)
    pe = pd.DataFrame(por_escola)
    pe.insert(0, "documentos_dev", dev["escola"].value_counts())
    pe.to_csv(OUT / "cv_f1_por_escola.csv")
    melhor_modelo = tabela.loc[tabela["f1_macro_mean"].idxmax(), "modelo"]
    cm = confusion_matrix(y, oofs[melhor_modelo], labels=escolas, normalize="true")
    pd.DataFrame(cm.round(3), index=escolas, columns=escolas).to_csv(OUT / f"cv_confusao_{melhor_modelo}.csv")
    info = {"data": dt.datetime.now().isoformat(timespec="seconds"), "commit": _commit(), "seed": cfg["seed"],
            "cv": cfg["cv"], "texto": cfg["classificacao"]["texto"],
            "embeddings": cfg["representacoes"]["embeddings"]["modelo"],
            "classes_pequenas": cfg["classificacao"]["classes_pequenas"], "documentos_dev": len(dev),
            "melhor_modelo": melhor_modelo, "duracao_min": round((time.time() - t0) / 60, 1),
            "nota": "CV usada para afinar: o score da melhor combinação é otimista"}
    (OUT / "cv_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nF1 por escola (média ± dp nos folds):\n{pe.to_string()}")
    if tabela["f1_macro_mean"].max() > 0.95:
        print("\nALARME: F1-macro > 0,95. Procurar a fuga antes de aceitar o resultado.")
    print(f"\nresultados em {OUT}/ ({info['duracao_min']} min)")


if __name__ == "__main__":
    main()
