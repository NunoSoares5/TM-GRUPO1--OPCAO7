"""Resumo da análise de falhas (F9): conta os casos por categoria, com um exemplo de cada.

    python -m src.apresentacao.falhas_resumo                          # lê annotations/falhas.csv
    python -m src.apresentacao.falhas_resumo --entrada outra.csv --saida pasta/   # para testar

A folha annotations/falhas.csv tem os 40 erros do LinearSVC sorteados no teste. A coluna
`categoria` é preenchida pelos membros do grupo, depois de lerem os resumos; este
script só conta. Recusa correr enquanto houver linhas sem categoria.

Saída (em results/falhas/):
- categorias.csv: categoria, nº de casos, % dos casos e um exemplo (o caso com o menor `n`);
- categorias.tex: a mesma tabela em LaTeX, com vírgula decimal.
O exemplo é só o doc_id e as escolas: o excerto do resumo para o artigo é escolhido pelos membros.
"""
import argparse
from pathlib import Path

import pandas as pd


def resumir(folha):
    """Conta os casos da folha de falhas por categoria, com a % e um exemplo de cada (o caso com o menor n).
    Chamada pelo main(); recusa correr enquanto houver casos sem categoria, porque quem a preenche é o grupo."""
    vazias = folha["categoria"].isna() | (folha["categoria"].astype(str).str.strip() == "")
    if vazias.any():
        raise SystemExit(f"{vazias.sum()} de {len(folha)} casos ainda sem categoria "
                         f"(n = {folha.loc[vazias, 'n'].tolist()}). Preencham a folha primeiro.")

    folha = folha.assign(categoria=folha["categoria"].str.strip()).sort_values("n")
    linhas = []
    for categoria, casos in folha.groupby("categoria", sort=False):
        exemplo = casos.iloc[0]   # o caso com o menor n
        linhas.append({"categoria": categoria,
                       "casos": len(casos),
                       "%": round(100 * len(casos) / len(folha), 1),
                       "exemplo_n": exemplo["n"],
                       "exemplo_doc_id": exemplo["doc_id"],
                       "exemplo_escola_verdadeira": exemplo["escola_verdadeira"],
                       "exemplo_escola_prevista": exemplo["escola_prevista"]})
    tabela = pd.DataFrame(linhas).sort_values(["casos", "categoria"], ascending=[False, True])
    assert tabela["casos"].sum() == len(folha)
    return tabela.reset_index(drop=True)


def curto(escola):
    """Tira o prefixo do nome de uma escola ('Escola de Engenharia' -> 'Engenharia'), para a tabela caber.
    Usada pelo latex."""
    for prefixo in ("Escola Superior de ", "Escola de ", "Instituto de Investigação ", "Instituto de "):
        if escola.startswith(prefixo):
            return escola[len(prefixo):]
    return escola


def latex(tabela, total):
    """Escreve a tabela das categorias de falhas em LaTeX (booktabs), com vírgula decimal e uma linha de total.
    Chamada pelo main(), que a grava em results/falhas/categorias.tex."""
    def tex(s):
        """Encurta o nome de uma escola e escapa os caracteres especiais do LaTeX (&, %, _).
        Usada só dentro do latex, em cada célula de texto."""
        return curto(str(s)).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")

    linhas = [r"\begin{tabular}{lrrl}", r"\toprule",
              r"Categoria & Casos & \% & Exemplo (verdadeira $\rightarrow$ prevista) \\", r"\midrule"]
    for _, r in tabela.iterrows():
        pct = f"{r['%']:.1f}".replace(".", "{,}")
        linhas.append(f"{tex(r['categoria'])} & {r['casos']} & {pct} & caso {r['exemplo_n']}: "
                      f"{tex(r['exemplo_escola_verdadeira'])} $\\rightarrow$ {tex(r['exemplo_escola_prevista'])} \\\\")
    linhas += [r"\midrule", f"Total & {total} & 100 & \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(linhas) + "\n"


def main():
    """Ponto de entrada (python -m src.apresentacao.falhas_resumo [--entrada --saida]): lê a folha de falhas
    preenchida pelo grupo (annotations/falhas.csv) e grava em results/falhas/ o categorias.csv e o .tex."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default="annotations/falhas.csv")
    ap.add_argument("--saida", default="results/falhas")
    args = ap.parse_args()

    folha = pd.read_csv(args.entrada, encoding="utf-8-sig")
    print(f"{len(folha)} casos em {args.entrada}")
    tabela = resumir(folha)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(saida / "categorias.csv", index=False)
    (saida / "categorias.tex").write_text(latex(tabela, len(folha)), encoding="utf-8")
    print(tabela[["categoria", "casos", "%", "exemplo_n"]].to_string(index=False))
    print(f"-> {saida / 'categorias.csv'} e .tex")


if __name__ == "__main__":
    main()
