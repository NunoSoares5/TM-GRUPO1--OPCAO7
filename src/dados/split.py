"""Divisão desenvolvimento/teste (fase F3 do PLANO.md). Corre UMA vez e o resultado vai para o git.

80/20 estratificada pela escola, sorteando grupos de quase-duplicados (grupo_dup): os duplicados
ficam sempre do mesmo lado.
A verificação temporal faz-se dentro do desenvolvimento (PLANO.md, secção 8), nunca no teste.

Uso:
    python -m src.dados.split    # cria data/splits/{dev,test}_ids.txt e info.json; recusa se já existirem
Noutros módulos:
    from src.dados.split import load_dev, load_test
"""
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.dados.build_corpus import select

SPLITS = Path("data/splits")
SEM_LIMPEZA = "resumo_pt_sem_limpeza"   # resumo antes da remoção das menções: revela o rótulo


def _config():
    """Lê e devolve o config.yaml como dicionário.
    Usada pelo _load e quando o script corre (make_split)."""
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def _selected_corpus(cfg, verbose=False):
    """Lê o corpus.parquet e aplica o funil (select), com o id como índice: são os documentos do estudo.
    Usada pelo make_split e pelo _load."""
    df = pd.read_parquet(cfg["corpus"]["output"])
    return select(df, cfg, verbose=verbose).set_index("id")


def make_split(cfg):
    """Divide os documentos do estudo em dev (80%) e teste (20%), sorteando grupos de quase-duplicados
    estratificados pela escola, e grava os IDs em data/splits/. Correu uma única vez (4 nov), quando o
    script foi executado; recusa correr se o test_ids.txt já existir."""
    if (SPLITS / "test_ids.txt").exists():
        raise SystemExit("data/splits/test_ids.txt já existe: o split está congelado.")
    df = _selected_corpus(cfg, verbose=True)
    # Estratificação exata ao nível dos grupos de quase-duplicados (quase todos com 1 documento).
    # O StratifiedGroupKFold é ganancioso e deixava as escolas pequenas desproporcionadas
    # (Enfermagem com 12,5% no teste, I3Bs com 31%).
    groups = df.groupby("grupo_dup")["escola"].agg(lambda s: s.mode()[0])
    _, test_groups = train_test_split(groups.index, test_size=0.2, stratify=groups.values,
                                      random_state=cfg["seed"])
    in_test = df["grupo_dup"].isin(test_groups)
    dev, test = df[~in_test], df[in_test]

    assert not set(dev.index) & set(test.index), "IDs no dev e no teste"
    assert len(dev) + len(test) == len(df)
    assert not set(dev["grupo_dup"]) & set(test["grupo_dup"]), "grupo de quase-duplicados dos dois lados"
    assert set(test["escola"]) == set(df["escola"]), "há escolas sem documentos no teste"

    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, part in [("dev", dev), ("test", test)]:
        (SPLITS / f"{name}_ids.txt").write_text("\n".join(sorted(part.index)) + "\n", encoding="utf-8")
    info = {"criado": dt.date.today().isoformat(), "seed": cfg["seed"], "selecao": cfg["selecao"],
            "min_palavras": cfg["corpus"]["min_palavras"], "n_dev": len(dev), "n_test": len(test)}
    (SPLITS / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    counts = pd.DataFrame({"dev": dev["escola"].value_counts(), "teste": test["escola"].value_counts()})
    counts["% dev"] = (100 * counts["dev"] / len(dev)).round(1)
    counts["% teste"] = (100 * counts["teste"] / len(test)).round(1)
    print(f"\ndev: {len(dev)}  teste: {len(test)} ({100 * len(test) / len(df):.1f}%)\n{counts.to_string()}")
    print(f"\nano médio: dev {dev['ano'].mean():.2f}  teste {test['ano'].mean():.2f}; "
          f"doutoramentos: dev {100 * (dev['tipo'] == 'doutoramento').mean():.1f}%  "
          f"teste {100 * (test['tipo'] == 'doutoramento').mean():.1f}%; "
          f"relatórios de estágio: dev {100 * dev['relatorio_estagio'].mean():.1f}%  "
          f"teste {100 * test['relatorio_estagio'].mean():.1f}%")


def _load(part, sem_limpeza=False):
    """Carrega uma parte ('dev' ou 'test') a partir dos IDs de data/splits/: os IDs definem a população do
    estudo e o corpus só fornece o conteúdo. Usada pelo load_dev e pelo load_test; verifica que os filtros
    não mudaram e que nenhum grupo fica nos dois lados, e avisa se faltarem documentos."""
    cfg = _config()
    info = json.loads((SPLITS / "info.json").read_text(encoding="utf-8"))
    if info["selecao"] != cfg["selecao"] or info["min_palavras"] != cfg["corpus"]["min_palavras"]:
        raise RuntimeError("a seleção em config.yaml mudou depois do split (comparar com data/splits/info.json)")
    df = _selected_corpus(cfg)
    if SEM_LIMPEZA not in df:
        raise RuntimeError("corpus de antes da correção da limpeza (6 nov): correr python -m src.dados.build_corpus")
    ids = {p: (SPLITS / f"{p}_ids.txt").read_text(encoding="utf-8").split() for p in ("dev", "test")}
    assert not set(ids["dev"]) & set(ids["test"]), "IDs no dev e no teste"
    # Os grupos são recalculados em cada build_corpus: nenhum pode ficar dos dois lados do split congelado.
    grupos = {p: set(df.loc[df.index.intersection(ids[p]), "grupo_dup"]) for p in ids}
    assert not grupos["dev"] & grupos["test"], "grupo de quase-duplicados com documentos no dev e no teste"
    # Num corpus recolhido noutro dia o repositório pode ter mudado: avisar, nunca misturar em silêncio.
    extra = set(df.index) - set(ids["dev"]) - set(ids["test"])
    missing = [i for i in ids[part] if i not in df.index]
    if extra:
        print(f"aviso: {len(extra)} documentos selecionados não estão no split e foram ignorados")
    if missing:
        print(f"aviso: {len(missing)} documentos do {part} não estão no corpus (alterados ou removidos "
              f"no repositório depois da recolha original)")
    out = df.loc[[i for i in ids[part] if i in df.index]].reset_index()
    return out if sem_limpeza else out.drop(columns=SEM_LIMPEZA)


def load_dev(sem_limpeza=False):
    """Devolve os documentos do dev; é o que usa todo o desenvolvimento (CV, ablação, tópicos, regras da IE).
    sem_limpeza=True junta a coluna resumo_pt_sem_limpeza, com as menções à escola e ao curso: só serve
    para medir a fuga na ablação e nunca entra no modelo principal."""
    return _load("dev", sem_limpeza)


def load_test(final=False):
    """Devolve os documentos do teste, só para a avaliação final: exige final=True explícito, senão dá erro.
    Usada apenas pelo avaliacao_final.py (com --final) e pela reprodução (reproduce.py)."""
    if not final:
        raise RuntimeError("o conjunto de teste só se usa na avaliação final: load_test(final=True)")
    return _load("test")


if __name__ == "__main__":
    make_split(_config())
