"""Reproduz a tabela principal do artigo com um único comando (enunciado).

    python reproduce.py            # tabela principal -> results/reproducao/ (+ LaTeX)
    python reproduce.py --ensaio   # o mesmo caminho, só com o dev (verifica a instalação sem ler o teste)

Cada passo só corre se o resultado ainda não existir:
1. **Dados:** data/processed/corpus.parquet. Se faltar, recolhe do RepositóriUM os registos de
   data_manifest/handles.txt (python -m src.dados.harvest, ~10 min) e constrói o corpus
   (python -m src.dados.build_corpus, ~6 min). O repositório pode ter mudado desde a recolha original: os
   carregadores avisam quantos documentos faltam.
2. **Divisão:** data/splits/ está no git e não se refaz. O carregador verifica-a.
3. **Representações do dev:** a cache do spaCy (~8 min) e a dos embeddings (22 min a 1 h em CPU).
4. **Tabela principal:** treina em todo o dev os modelos da F6, com os hiperparâmetros escolhidos na CV
   (config.yaml), e avalia-os no teste, com o código da avaliação final (src/classificacao/avaliacao_final.py).
5. **Comparação** com a tabela oficial (results/teste/tabela_principal.csv). Escreve as duas em LaTeX.

Os modelos não mudam: é a mesma avaliação, corrida outra vez para verificar que se reproduz. O
resultado oficial é o de results/teste/, obtido uma única vez.
Máquina de referência: 4 cores, 7 GB de RAM, sem GPU. Sem serviços pagos.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

OFICIAL = Path("results/teste/tabela_principal.csv")
NOMES = {"baseline_maioritaria": ("Baseline (classe maioritária)", "—"),
         "baseline_estratificada": ("Baseline (estratificada)", "—"),
         "complement_nb": ("Complement Naive Bayes", "TF-IDF"),
         "regressao_logistica": ("Regressão Logística", "TF-IDF"),
         "linear_svc": ("LinearSVC", "TF-IDF"),
         "regressao_logistica_embeddings": ("Regressão Logística", "embeddings"),
         "linear_svc_tfidf_embeddings": ("LinearSVC", "TF-IDF + embeddings")}


def passo(titulo):
    """Escreve no ecrã o título de um passo da reprodução.
    Usada pelo main(), no início de cada um dos 5 passos."""
    print(f"\n=== {titulo} ===", flush=True)


def correr(*modulo):
    """Corre um módulo do projeto num processo à parte (python -m ...) e para se ele falhar.
    Usada pelo main(), para a recolha e a construção do corpus quando faltam."""
    subprocess.run([sys.executable, "-m", *modulo], check=True)


def _n(x):
    """Escreve um número com 3 casas e vírgula decimal em LaTeX: 0.845 -> '0{,}845'.
    Usada pelo tabela_latex."""
    return f"{x:.3f}".replace(".", "{,}")


def tabela_latex(df):
    """Escreve a tabela principal em LaTeX (booktabs), com o IC95% do F1-macro e vírgula decimal (artigo em PT).
    Usada pelo main(), para a tabela reproduzida e para a oficial."""
    linhas = [r"\begin{tabular}{llcccc}", r"\toprule",
              r"Modelo & Representação & F1-macro [IC95\%] & Accuracy & Só teses & Só relatórios \\", r"\midrule"]
    for _, r in df.iterrows():
        modelo, rep = NOMES.get(r["modelo"], (r["modelo"], r["representacao"]))
        linhas.append(f"{modelo} & {rep} & {_n(r['f1_macro'])} [{_n(r['f1_macro_ic95_inf'])}; "
                      f"{_n(r['f1_macro_ic95_sup'])}] & {_n(r['accuracy'])} & {_n(r['f1_macro_so_teses'])} & "
                      f"{_n(r['f1_macro_so_relatorios'])} \\\\")
    return "\n".join(linhas + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    """Ponto de entrada (python reproduce.py [--ensaio]): refaz o que faltar (corpus, caches do dev), avalia os
    modelos com o código da avaliação final e compara com a tabela oficial. Com --ensaio usa só o dev e não
    lê o teste."""
    ap = argparse.ArgumentParser(description="Reproduz a tabela principal do artigo")
    ap.add_argument("--ensaio", action="store_true", help="só com o dev, sem ler o teste")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    passo("1. dados")
    if not Path(cfg["corpus"]["output"]).exists():
        if not Path(cfg["harvest"]["raw_dir"]).exists():
            print("a recolher do RepositóriUM (~10 min; os pedidos têm pausas)…")
            correr("src.dados.harvest")
        correr("src.dados.build_corpus")
    print(f"corpus: {cfg['corpus']['output']}")

    passo("2. divisão (congelada em data/splits/)")
    from src.dados.split import load_dev
    print(f"dev: {len(load_dev())} documentos")

    passo("3. representações do dev (caches)")
    from src.preprocessamento.features import calcular_embeddings_dev, embeddings_dev
    from src.preprocessamento.preprocess import cache_dev
    cache_dev()                                    # calcula a cache do spaCy se faltar ou estiver velha
    try:
        embeddings_dev(cfg)
        print("embeddings do dev: cache válida")
    except RuntimeError:
        print("a calcular os embeddings do dev (22 min a 1 h em CPU)…")
        calcular_embeddings_dev(cfg)

    passo("4. tabela principal")
    from src.classificacao.avaliacao_final import executar
    out, tabela = executar(cfg, "ensaio" if args.ensaio else "reproducao")
    (out / "tabela_principal.tex").write_text(tabela_latex(tabela), encoding="utf-8")

    passo("5. comparação com a tabela oficial")
    if OFICIAL.exists():
        oficial = pd.read_csv(OFICIAL)
        OFICIAL.with_suffix(".tex").write_text(tabela_latex(oficial), encoding="utf-8")
        if args.ensaio:
            print("ensaio: os números são do dev e não se comparam com a tabela oficial")
        else:
            m = oficial.merge(tabela, on="modelo", suffixes=("_oficial", "_reproduzido"))
            # resultado modelo a modelo: um só modelo diferente não marca a tabela inteira
            m["diferenca"] = (m["f1_macro_oficial"] - m["f1_macro_reproduzido"]).abs()
            m["estado"] = np.where(m["diferenca"] < 0.005, "reproduzido", "DIFERENTE")
            print(m[["modelo", "f1_macro_oficial", "f1_macro_reproduzido", "diferenca", "estado"]]
                  .to_string(index=False))
            iguais = int((m["estado"] == "reproduzido").sum())
            print(f"\n{iguais} de {len(m)} modelos reproduzidos (diferença < 0,005 no F1-macro)")
            if iguais < len(m):
                print("nos modelos DIFERENTE: ver versões, sementes e dados")
    print(f"\ntabela em {out}/tabela_principal.csv e .tex")


if __name__ == "__main__":
    main()
