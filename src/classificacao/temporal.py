"""Teste temporal dentro do dev (PLANO.md §8): o modelo envelhece?

Treina com os resumos de 2012–2020 e valida nos de 2021–2025. O F1 desta divisão não se pode comparar
diretamente com o da CV, porque o treino é mais pequeno. Por isso compara-se com divisões
aleatórias com os mesmos tamanhos de treino e de validação, estratificadas pela escola e por grupos
de quase-duplicados, repetidas com várias sementes (config.yaml, classificacao.temporal).
Se o F1 temporal ficar abaixo do intervalo das aleatórias, o vocabulário de cada escola mudou com o
tempo. Mesmo modelo da ablação. Nunca usa o teste.

Uso (a partir da raiz do repositório):
    python -m src.classificacao.temporal      # -> results/classificacao/temporal*.csv
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.classificacao.classify import OUT, _commit, _um_fold, pipeline_escolhido
from src.preprocessamento.features import textos_dev


def divisao_temporal(dev, ultimo_ano):
    """Divide o dev no tempo: treino até `ultimo_ano`, validação depois. Um grupo de quase-duplicados com
    documentos nos dois períodos fica todo no treino. Chamada pelo main(); devolve (treino, validação, nº de
    documentos recentes que saíram por o grupo estar no treino)."""
    treino = (dev["ano"] <= ultimo_ano).to_numpy()
    grupos_treino = set(dev.loc[treino, "grupo_dup"])
    val = ~treino & ~dev["grupo_dup"].isin(grupos_treino).to_numpy()
    return np.flatnonzero(treino), np.flatnonzero(val), int((~treino & ~val).sum())


def divisao_aleatoria(dev, n_val, seed):
    """Divisão aleatória de comparação: validação com ~n_val documentos, sorteados por grupos e estratificados
    pela escola; o resto treina. Chamada pelo main() com várias sementes, com os mesmos tamanhos da temporal."""
    grupos = dev.groupby("grupo_dup")["escola"].agg(lambda s: s.mode()[0])
    _, g_val = train_test_split(grupos.index, test_size=n_val / len(dev), stratify=grupos.values, random_state=seed)
    val = dev["grupo_dup"].isin(g_val).to_numpy()
    return np.flatnonzero(~val), np.flatnonzero(val)


def main():
    """Ponto de entrada (python -m src.classificacao.temporal): treina em 2012–2020 e valida em 2021–2025,
    compara com divisões aleatórias do mesmo tamanho e grava o temporal.csv e o F1 por escola."""
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    dev, X = textos_dev(**cfg["classificacao"]["texto"])
    y = dev["escola"].to_numpy()
    escolas = dev["escola"].value_counts().index.tolist()
    tc = cfg["classificacao"]["temporal"]
    pipe = pipeline_escolhido(cfg)

    tr, va, n_fora = divisao_temporal(dev, tc["ultimo_ano_treino"])
    assert not set(dev["grupo_dup"].iloc[tr]) & set(dev["grupo_dup"].iloc[va])
    print(f"temporal: treino {len(tr)} (≤ {tc['ultimo_ano_treino']}), validação {len(va)} "
          f"(> {tc['ultimo_ano_treino']}); {n_fora} documentos recentes fora por o grupo estar no treino")
    p, t_fit, _ = _um_fold(clone(pipe), X, y, tr, va)
    linhas = [{"divisao": "temporal", "semente": None, "treino": len(tr), "validacao": len(va),
               "f1_macro": f1_score(y[va], p, average="macro", zero_division=0)}]
    por_escola = {"temporal": f1_score(y[va], p, labels=escolas, average=None, zero_division=0)}
    composicao = pd.DataFrame({"% treino temporal": dev["escola"].iloc[tr].value_counts(normalize=True),
                               "% validação temporal": dev["escola"].iloc[va].value_counts(normalize=True)})

    aleat = []
    for i in range(tc["repeticoes_aleatorias"]):
        s = cfg["seed"] + i
        tr_a, va_a = divisao_aleatoria(dev, len(va), s)
        p_a, _, _ = _um_fold(clone(pipe), X, y, tr_a, va_a)
        linhas.append({"divisao": "aleatória", "semente": s, "treino": len(tr_a), "validacao": len(va_a),
                       "f1_macro": f1_score(y[va_a], p_a, average="macro", zero_division=0)})
        aleat.append(f1_score(y[va_a], p_a, labels=escolas, average=None, zero_division=0))
        print(f"aleatória (semente {s}): treino {len(tr_a)}, validação {len(va_a)}, F1-macro {linhas[-1]['f1_macro']:.3f}")

    t = pd.DataFrame(linhas).round(4)
    t.to_csv(OUT / "temporal.csv", index=False)
    a = np.array(aleat)
    pe = pd.DataFrame({"temporal": por_escola["temporal"], "aleatoria_media": a.mean(0), "aleatoria_dp": a.std(0, ddof=1)},
                      index=escolas)
    pe["temporal_menos_aleatoria"] = pe["temporal"] - pe["aleatoria_media"]
    pe = pe.join(composicao).round(3)
    pe.to_csv(OUT / "temporal_por_escola.csv")
    f_a = t.loc[t["divisao"] == "aleatória", "f1_macro"]
    info = {"modelo": cfg["classificacao"]["modelo_analises"], "commit": _commit(), "seed": cfg["seed"], **tc,
            "f1_temporal": round(t.loc[0, "f1_macro"], 4), "f1_aleatoria_media": round(f_a.mean(), 4),
            "f1_aleatoria_dp": round(f_a.std(ddof=1), 4),
            "f1_aleatoria_min_max": [round(float(f_a.min()), 4), round(float(f_a.max()), 4)],
            "duracao_min": round((time.time() - t0) / 60, 1)}
    (OUT / "temporal_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nF1-macro temporal {info['f1_temporal']:.3f} vs aleatória {info['f1_aleatoria_media']:.3f} ± "
          f"{info['f1_aleatoria_dp']:.3f} (mín–máx {info['f1_aleatoria_min_max']})")
    print(f"\npor escola:\n{pe.to_string()}\n\nresultados em {OUT}/temporal*.csv ({info['duracao_min']} min)")


if __name__ == "__main__":
    main()
