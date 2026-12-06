"""Ablação no dev (fase F6 do PLANO.md): muda uma peça de cada vez e mede o efeito no F1-macro.

Mesmos folds, mesma semente e mesmo modelo: o LinearSVC com os hiperparâmetros escolhidos na CV
(config.yaml, classificacao.escolhidos), que não são re-afinados para cada variante. Só muda a peça
indicada.
A diferença para o modelo completo é calculada fold a fold (comparação emparelhada): a média e o
desvio-padrão das 5 diferenças e o nº de folds em que a variante fica acima. Nunca usa o teste.

Uso (a partir da raiz do repositório):
    python -m src.classificacao.ablacao       # -> results/classificacao/ablacao.csv
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.classificacao.classify import OUT, _commit, _um_fold, folds, pipeline_escolhido
from src.preprocessamento.preprocess import cache_dev, cache_dev_sem_limpeza, termos

# Cada variante muda uma só coisa face ao modelo completo (config.yaml, classificacao.texto).
VARIANTES = {
    "completo (lemas + AO90 + stopwords; só resumo; uni+bigramas)": {},
    "sem normalização AO90": {"ao90": False},
    "stemming RSLP em vez de lemas": {"forma": "stem"},
    "sem stemming nem lemas (tokens)": {"forma": "token"},
    "sem stopwords NLTK": {"stopwords": False},
    "só unigramas": {"tfidf__ngram_range": (1, 1)},
    "resumo + título": {"campos": ["resumo_pt", "titulo"]},
    "resumo + palavras-chave": {"campos": ["resumo_pt", "palavras_chave"]},
    "SEM remoção das menções à escola/curso (mede a fuga)": {"sem_limpeza": True},
    "treino e validação só com teses (sem relatórios)": {"so_teses": True},
}


def textos(cache, campos, ao90, stopwords, forma):
    """Junta o texto pré-processado de um ou mais campos (resumo, título, palavras-chave) na variante pedida
    (AO90, stopwords, forma). Usada pelo main() para construir o texto de cada variante da ablação."""
    partes = [termos(cache, campo=c, ao90_on=ao90, stopwords=stopwords, forma=forma) for c in campos]
    return [" ".join(p for p in ps if p) for ps in zip(*partes)]


def main():
    """Ponto de entrada (python -m src.classificacao.ablacao): treina o LinearSVC escolhido em cada variante (muda
    uma peça de cada vez), nos mesmos folds, e grava o ablacao.csv com a diferença emparelhada para o modelo
    completo."""
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    dev, cache, _ = cache_dev()
    y = dev["escola"].to_numpy()
    teses = ~dev["relatorio_estagio"].to_numpy()
    splits = folds(dev, cfg["cv"]["n_folds"], cfg["seed"])
    base = cfg["classificacao"]["texto"]
    modelo = cfg["classificacao"]["modelo_analises"]

    linhas, por_fold = [], {}
    for nome, v in VARIANTES.items():
        c = cache_dev_sem_limpeza() if v.get("sem_limpeza") else cache
        X = textos(c, v.get("campos", [base["campo"]]), v.get("ao90", base["ao90"]),
                   v.get("stopwords", base["stopwords"]), v.get("forma", base["forma"]))
        pipe = pipeline_escolhido(cfg)
        if "tfidf__ngram_range" in v:
            pipe.set_params(tfidf__ngram_range=v["tfidf__ngram_range"])
        sp = [(tr[teses[tr]], va[teses[va]]) for tr, va in splits] if v.get("so_teses") else splits
        res = Parallel(n_jobs=cfg["cv"]["n_jobs"])(delayed(_um_fold)(clone(pipe), X, y, tr, va) for tr, va in sp)
        f1 = np.array([f1_score(y[va], p, average="macro", zero_division=0) for (_, va), (p, _, _) in zip(sp, res)])
        # F1 só nas teses da validação: é a métrica comparável com a variante "só com teses"
        f1_teses = np.array([f1_score(y[va][teses[va]], p[teses[va]], average="macro", zero_division=0)
                             for (_, va), (p, _, _) in zip(sp, res)])
        por_fold[nome] = (f1, f1_teses)
        linhas.append({"variante": nome, "f1_macro_mean": f1.mean(), "f1_macro_std": f1.std(ddof=1),
                       "f1_macro_so_teses_mean": f1_teses.mean(), "documentos_treino_por_fold": int(np.mean([len(tr) for tr, _ in sp]))})
        print(f"{nome:<58} F1-macro {f1.mean():.3f} ± {f1.std(ddof=1):.3f}   só teses {f1_teses.mean():.3f}")

    ref, ref_teses = por_fold[next(iter(VARIANTES))]
    for l in linhas:
        f1, f1_teses = por_fold[l["variante"]]
        # a variante só com teses compara-se com o completo avaliado nas mesmas teses
        d = f1_teses - ref_teses if VARIANTES[l["variante"]].get("so_teses") else f1 - ref
        l.update({"delta_vs_completo_mean": d.mean(), "delta_vs_completo_std": d.std(ddof=1),
                  "folds_acima_do_completo": int((d > 0).sum())})
    t = pd.DataFrame(linhas).round(4)
    t.to_csv(OUT / "ablacao.csv", index=False)
    info = {"modelo": modelo, "hiperparametros": cfg["classificacao"]["escolhidos"][modelo], "commit": _commit(),
            "seed": cfg["seed"], "cv": cfg["cv"], "duracao_min": round((time.time() - t0) / 60, 1),
            "nota": "hiperparâmetros fixos, escolhidos na CV do modelo completo; delta emparelhado fold a fold"}
    (OUT / "ablacao_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{t[['variante', 'delta_vs_completo_mean', 'delta_vs_completo_std', 'folds_acima_do_completo']].to_string(index=False)}")
    print(f"\nresultados em {OUT}/ablacao.csv ({info['duracao_min']} min)")


if __name__ == "__main__":
    main()
