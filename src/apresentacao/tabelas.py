"""Tabelas LaTeX do artigo, feitas só a partir de results/ e annotations/ (nunca do corpus nem do teste).

    python -m src.apresentacao.tabelas        # -> results/tabelas/*.tex

Tabelas (booktabs, vírgula decimal como no reproduce.py):
1. ablacao.tex    ablação no dev (CV de 5 folds, LinearSVC): F1-macro e Δ face ao completo
2. ie.tex         extração de informação nos 100 reservados (P, R, F1 com IC95%), exata e parcial,
                  com a concordância entre anotadores (B face a A, nos 30) ao lado
3. custo.tex      tempo de treino, inferência, memória e disco de cada modelo
4. topicos.tex    os 15 tópicos: rótulo do grupo, nº de documentos, peso, coerência e palavras

A tabela principal (teste) já é escrita pelo reproduce.py em results/teste/tabela_principal.tex.
Os títulos das teses (colunas representativo_* do topicos.csv) nunca entram nas tabelas.
"""
from pathlib import Path

import pandas as pd
import yaml

SAIDA = Path("results/tabelas")

MODELOS = {"baseline_maioritaria": "Baseline (classe maioritária)",
           "baseline_estratificada": "Baseline (estratificada)",
           "complement_nb": "Complement NB (TF-IDF)",
           "regressao_logistica": "Regressão Logística (TF-IDF)",
           "linear_svc": "LinearSVC (TF-IDF)",
           "regressao_logistica_embeddings": "Regressão Logística (embeddings)",
           "linear_svc_tfidf_embeddings": "LinearSVC (TF-IDF + embeddings)",
           "ie": "Extração de informação (regras v2)",
           "topicos": "Tópicos (BERTopic, k = 15)"}


def n(x, casas=3, sinal=False):
    """Escreve um número com vírgula decimal em LaTeX (0.845 -> '0{,}845'), com sinal se pedido; '—' se faltar.
    Usada por todas as tabela_* e pelo ic."""
    if pd.isna(x):
        return "—"
    texto = f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"
    return texto.replace("-", "$-$").replace(".", "{,}")


def ic(texto):
    """Converte um IC95% como vem nos CSV da IE ('0.286–0.552') em '[0{,}286; 0{,}552]'.
    Usada pelo tabela_ie."""
    inf, sup = texto.split("–")
    return f"[{n(float(inf))}; {n(float(sup))}]"


def tex_escape(texto):
    """Escapa os caracteres especiais do LaTeX (&, %, _, #) num texto.
    Usada pelas tabela_*, nos nomes das variantes, dos rótulos e das palavras."""
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        texto = texto.replace(a, b)
    return texto


def gravar(nome, colunas, cabecalho, linhas):
    """Monta uma tabela booktabs (cabeçalho, linhas) e grava-a em results/tabelas/<nome>.tex.
    Usada por todas as tabela_*."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    corpo = [rf"\begin{{tabular}}{{{colunas}}}", r"\toprule", cabecalho + r" \\", r"\midrule"]
    corpo += [linha + r" \\" for linha in linhas]
    corpo += [r"\bottomrule", r"\end{tabular}"]
    (SAIDA / f"{nome}.tex").write_text("\n".join(corpo) + "\n", encoding="utf-8")
    print(f"  {SAIDA / nome}.tex ({len(linhas)} linhas)")


# --- 1. Ablação --------------------------------------------------------------------------------------

def tabela_ablacao():
    """Escreve a tabela da ablação (F1-macro de cada variante e a diferença para o modelo completo) a partir do
    results/classificacao/ablacao.csv. Chamada pelo main()."""
    a = pd.read_csv("results/classificacao/ablacao.csv")
    linhas = []
    for _, r in a.iterrows():
        linhas.append(f"{tex_escape(r['variante'])} & {n(r['f1_macro_mean'])} $\\pm$ {n(r['f1_macro_std'])} & "
                      f"{n(r['delta_vs_completo_mean'], sinal=True)} $\\pm$ {n(r['delta_vs_completo_std'])} & "
                      f"{r['folds_acima_do_completo']}/5")
    gravar("ablacao", "lccc",
           r"Variante & F1-macro (média $\pm$ dp) & $\Delta$ face ao completo & Folds acima", linhas)


# --- 2. Extração de informação -----------------------------------------------------------------------

def tabela_ie():
    """Escreve a tabela da extração de informação nos 100 reservados (P, R, F1 com IC95%, exata e parcial), com
    a concordância entre anotadores ao lado. Chamada pelo main()."""
    av = pd.read_csv("results/ie/avaliacao.csv")
    co = pd.read_csv("results/ie/concordancia.csv")
    assert list(av[["correspondencia", "tipo"]].itertuples(index=False)) == \
        list(co[["correspondencia", "tipo"]].itertuples(index=False)), "linhas da IE e da concordância diferentes"
    linhas = []
    for (_, r), (_, c) in zip(av.iterrows(), co.iterrows()):
        tipo = r"\textbf{total}" if r["tipo"] == "total" else r["tipo"]
        linhas.append(f"{r['correspondencia']} & {tipo} & {r['ouro']} & {r['previstas']} & "
                      f"{n(r['P'])} & {n(r['R'])} & {n(r['F1'])} {ic(r['F1_ic95'])} & "
                      f"{n(c['F1'])} {ic(c['F1_ic95'])}")
    gravar("ie", "llrrcccc",
           r"Correspondência & Tipo & Ouro & Previstas & P & R & F1 [IC95\%] & Concordância F1 [IC95\%]",
           linhas)


# --- 3. Custo ----------------------------------------------------------------------------------------

def tabela_custo():
    """Escreve a tabela do custo (tempo de treino, inferência, memória acima da base e disco de cada tarefa) a
    partir do results/custo/custo.csv. Chamada pelo main()."""
    c = pd.read_csv("results/custo/custo.csv")
    c = c[c["tarefa"] != "base"]
    linhas = []
    for _, r in c.iterrows():
        linhas.append(f"{MODELOS.get(r['tarefa'], tex_escape(r['tarefa']))} & {n(r['treino_s'], 2)} & "
                      f"{n(r['inferencia_s_por_1000_docs'], 3)} & {n(r['memoria_acima_da_base_mb'], 0)} & "
                      f"{n(r['tamanho_em_disco_mb'], 1)}")
    gravar("custo", "lrrrr",
           r"Tarefa & Treino (s) & Inferência (s/1000 docs) & Memória acima da base (MB) & Disco (MB)",
           linhas)


# --- 4. Tópicos --------------------------------------------------------------------------------------

def tabela_topicos():
    """Escreve a tabela dos 15 tópicos (rótulo do grupo, documentos, peso, coerência e palavras), sem os títulos
    das teses; confirma que os rótulos são os decididos pelo grupo. Chamada pelo main()."""
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["topicos"]["escolha"]
    t = pd.read_csv(Path("results/topicos") / f"final_{cfg['modelo']}_k{cfg['k']}" / "topicos.csv")
    t = t.drop(columns=[c for c in t.columns if c.startswith("representativo_")])   # títulos de teses
    # Os rótulos têm de ser os decididos pelo grupo (annotations/topicos_rotulos_final.csv).
    finais = pd.read_csv("annotations/topicos_rotulos_final.csv", encoding="utf-8-sig").set_index("topico")
    assert (t.set_index("topico")["rotulo"] == finais["rotulo_final"]).all(), "rótulos diferentes dos do grupo"
    linhas = []
    for _, r in t.iterrows():
        linhas.append(f"T{r['topico']} & {tex_escape(r['rotulo'])} & {r['n_docs']} & {n(r['peso_%'], 1)} & "
                      f"{n(r['coerencia_cv'])} & {tex_escape(r['palavras'])}")
    gravar("topicos", "llrrrp{6cm}",
           r"Tópico & Rótulo (grupo) & Documentos & Peso (\%) & C\_V & Palavras principais", linhas)


def main():
    """Ponto de entrada (python -m src.apresentacao.tabelas): escreve as tabelas LaTeX do artigo (ablação, IE,
    custo, tópicos) só a partir de results/ e annotations/, em results/tabelas/."""
    print("Tabelas ->", SAIDA)
    tabela_ablacao()
    tabela_ie()
    tabela_custo()
    tabela_topicos()


if __name__ == "__main__":
    main()
