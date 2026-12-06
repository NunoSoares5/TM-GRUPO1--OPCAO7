"""Métricas da classificação (fases F6 e F9 do PLANO.md): F1, matriz de confusão e incerteza por bootstrap.

As sementes vêm sempre de config.yaml, por isso não há valores por omissão.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def f1_macro(y_true, y_pred, labels=None):
    """Calcula o F1-macro só sobre as escolas presentes em y_true (ou só as de `labels` que lá estão): num
    subconjunto só de relatórios, uma escola ausente contaria F1 = 0 (docs/registo_ia.md, 9 nov). É a
    métrica principal: usada na CV (classify.metricas), pelo scores e pelo paired_bootstrap."""
    presentes = set(y_true)
    labels = [c for c in (labels if labels is not None else sorted(presentes)) if c in presentes]
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


def scores(y_true, y_pred, labels):
    """Calcula o F1-macro, a accuracy e o F1 de cada escola (NaN para as ausentes de y_true).
    Usada pelo bootstrap_ci, nos valores do teste e em cada reamostragem."""
    presentes = set(y_true)
    por_classe = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {"f1_macro": f1_macro(y_true, y_pred, labels), "accuracy": accuracy_score(y_true, y_pred),
            **{f"f1:{c}": (v if c in presentes else np.nan) for c, v in zip(labels, por_classe)}}


def confusion(y_true, y_pred, labels, normalize="true"):
    """Devolve a matriz de confusão como tabela (escolas reais nas linhas, previstas nas colunas), normalizada
    por linha por omissão. Usada pela avaliação final, para cada modelo no teste."""
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize),
                        index=labels, columns=labels)


def bootstrap_ci(y_true, y_pred, labels, seed, n=1000, alpha=0.05):
    """Calcula o IC95% por bootstrap (percentis) de cada métrica do scores, reamostrando os documentos com a
    semente do config.yaml. Usada pela avaliação final, para todos os valores reportados no teste."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    amostras = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        amostras.append(scores(y_true[idx], y_pred[idx], labels))
    amostras = pd.DataFrame(amostras)
    return pd.DataFrame({"valor": scores(y_true, y_pred, labels),
                         "ic_inf": amostras.quantile(alpha / 2),
                         "ic_sup": amostras.quantile(1 - alpha / 2)})


def paired_bootstrap(y_true, pred_a, pred_b, labels, seed, n=1000):
    """Compara dois modelos nas mesmas reamostras: diferença de F1-macro (A - B) com IC95% e a fração das
    reamostras em que A não é melhor. Usada pela avaliação final para comparar o SVC com os outros modelos."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(f1_macro(y_true[idx], pred_a[idx], labels) - f1_macro(y_true[idx], pred_b[idx], labels))
    diffs = np.array(diffs)
    return {"diferenca": float(np.mean(diffs)), "ic_inf": float(np.quantile(diffs, 0.025)),
            "ic_sup": float(np.quantile(diffs, 0.975)), "p_a_nao_melhor": float((diffs <= 0).mean())}
