"""Figuras do artigo e da apresentação, feitas só a partir de results/ (nunca do corpus nem do teste).

    python -m src.apresentacao.figuras        # -> results/figuras/*.pdf e *.png

Figuras:
1. confusao_linear_svc   matriz de confusão do modelo principal no teste, normalizada por linha
2. f1_por_escola         F1 do modelo principal por escola no teste, com o IC95% (bootstrap)
3. tendencias_topicos    proporção de cada um dos 15 tópicos por ano, com e sem relatórios de estágio,
                         com a significância do Mann-Kendall marcada
4. selecao_k             coerência (C_V, NPMI) e silhueta para cada k, LDA e BERTopic

Os números vêm todos dos CSV; aqui só se desenha. Vírgula decimal, como no artigo (PT).
Os PDF são gravados sem data de criação, para não mudarem de bytes de cada vez que se geram.
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # sem janela: só grava ficheiros
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import FuncFormatter

SAIDA = Path("results/figuras")
TESTE = Path("results/teste")
TOPICOS = Path("results/topicos")

# Cores (paleta validada para daltonismo): uma por série, sempre pela mesma ordem.
AZUL, LARANJA = "#257de0", "#f47230"
TEXTO, CINZA = "#191919", "#666666"

# Siglas oficiais das escolas da UMinho, para os eixos caberem na página.
SIGLAS = {
    "Escola de Engenharia": "EE",
    "Instituto de Educação": "IE",
    "Escola de Economia, Gestão e Ciência Política": "EEG",
    "Escola de Ciências": "EC",
    "Instituto de Ciências Sociais": "ICS",
    "Escola de Psicologia": "EPsi",
    "Escola de Direito": "ED",
    "Escola de Letras, Artes e Ciências Humanas": "ELACH",
    "Escola de Arquitetura, Arte e Design": "EAAD",
    "Escola de Medicina": "EMed",
    "Escola Superior de Enfermagem": "ESE",
    "Instituto de Investigação I3Bs": "I3Bs",
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": CINZA, "axes.labelcolor": TEXTO, "text.color": TEXTO,
    "xtick.color": CINZA, "ytick.color": CINZA,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def virgula(x, casas=2):
    """Escreve um número com vírgula decimal e `casas` casas: 0.845 -> '0,85'.
    Usada pelas figuras, nos números escritos nos gráficos e no eixo_virgula."""
    return f"{x:.{casas}f}".replace(".", ",")


def eixo_virgula(eixo, casas=2):
    """Devolve um formatador do matplotlib que escreve as marcas de um eixo com vírgula decimal.
    Usada pelas figuras, com set_major_formatter, para os eixos ficarem como no artigo (PT)."""
    return FuncFormatter(lambda v, _: virgula(v, casas))


def guardar(fig, nome):
    """Grava uma figura em results/figuras/ em PDF (sem data de criação, para os bytes não mudarem) e em PNG, e
    fecha-a. Usada por todas as figura_*."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / f"{nome}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(SAIDA / f"{nome}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  {SAIDA / nome}.pdf e .png")


def sigla(escola):
    """Devolve a sigla oficial de uma escola ('Escola de Engenharia' -> 'EE'), para os eixos caberem na página;
    dá erro se a escola não tiver sigla. Usada pelo figura_confusao e pelo figura_f1_por_escola."""
    if escola not in SIGLAS:
        raise KeyError(f"escola sem sigla em src/apresentacao/figuras.py: {escola!r}")
    return SIGLAS[escola]


# --- 1. Matriz de confusão -------------------------------------------------------------------------

def figura_confusao():
    """Desenha a matriz de confusão do LinearSVC no teste, normalizada por linha, a partir do CSV de
    results/teste/. Chamada pelo main()."""
    m = pd.read_csv(TESTE / "confusao_linear_svc_normalizada.csv", index_col=0)
    assert list(m.index) == list(m.columns), "linhas e colunas da matriz com escolas diferentes"
    # Normalizada por linha: cada linha (escola verdadeira) soma 1, a menos de arredondamentos.
    assert np.allclose(m.sum(axis=1), 1, atol=0.01), m.sum(axis=1)

    rotulos = [sigla(e) for e in m.index]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(rotulos)), rotulos, rotation=90)
    ax.set_yticks(range(len(rotulos)), rotulos)
    ax.set_xlabel("Escola prevista")
    ax.set_ylabel("Escola verdadeira")
    # Escreve só as células com pelo menos 1%, para a matriz se ler.
    for i in range(len(m)):
        for j in range(len(m)):
            v = m.values[i, j]
            if v >= 0.01:
                ax.text(j, i, virgula(v), ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 else TEXTO)
    barra = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    barra.ax.yaxis.set_major_formatter(eixo_virgula("y", 1))
    ax.set_title("LinearSVC (TF-IDF) no teste: proporção de cada escola verdadeira")
    guardar(fig, "confusao_linear_svc")


# --- 2. F1 por escola com IC95% ---------------------------------------------------------------------

def figura_f1_por_escola():
    """Desenha o F1 do LinearSVC por escola no teste, com o IC95% (bootstrap) e o F1-macro como referência.
    Chamada pelo main(); os números vêm de results/teste/."""
    f1 = pd.read_csv(TESTE / "f1_por_escola.csv")
    f1 = f1[f1["modelo"] == "linear_svc"].reset_index(drop=True)
    assert len(f1) == len(SIGLAS), f"esperava {len(SIGLAS)} escolas, há {len(f1)}"
    principal = pd.read_csv(TESTE / "tabela_principal.csv").set_index("modelo").loc["linear_svc"]

    # Ordem do CSV: da escola com mais documentos de teste para a com menos (a incerteza cresce).
    y = np.arange(len(f1))[::-1]
    erro = [f1["f1"] - f1["ic95_inf"], f1["ic95_sup"] - f1["f1"]]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.errorbar(f1["f1"], y, xerr=erro, fmt="o", color=AZUL, ecolor=AZUL, elinewidth=1.5,
                capsize=3, markersize=5)
    ax.axvline(principal["f1_macro"], color=CINZA, linestyle="--", linewidth=1,
               label=f"F1-macro no teste ({virgula(principal['f1_macro'], 3)})")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_yticks(y, [f"{sigla(e)} (n = {n})" for e, n in zip(f1["escola"], f1["documentos_teste"])])
    ax.set_xlim(0, 1.02)
    ax.xaxis.set_major_formatter(eixo_virgula("x", 1))
    ax.set_xlabel("F1 no teste (IC95%, bootstrap)")
    ax.grid(axis="y", visible=False)
    ax.set_title("LinearSVC (TF-IDF): F1 por escola; n = documentos no teste")
    guardar(fig, "f1_por_escola")


# --- 3. Tendências dos 15 tópicos -------------------------------------------------------------------

def marca(p, q):
    """Devolve o símbolo da significância de uma tendência: '**' com a correção FDR (q < 0,05), '*' só sem
    correção (p < 0,05), '' nos outros casos. Usada pelo figura_tendencias."""
    if q < 0.05:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def figura_tendencias():
    """Desenha a proporção de cada um dos 15 tópicos por ano, com e sem os relatórios de estágio, com o p e o q
    do Mann-Kendall em cada painel. Chamada pelo main(); os números vêm de results/topicos/."""
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["topicos"]["escolha"]
    pasta = TOPICOS / f"final_{cfg['modelo']}_k{cfg['k']}"
    com = pd.read_csv(pasta / "proporcao_por_ano.csv", index_col="ano")
    sem = pd.read_csv(pasta / "proporcao_por_ano_sem_relatorios.csv", index_col="ano")
    tend = pd.read_csv(pasta / "tendencias.csv").set_index("topico")
    rotulos = pd.read_csv(pasta / "topicos.csv").set_index("topico")["rotulo"]
    assert len(tend) == cfg["k"] == len(com.columns) == len(sem.columns)

    fig, eixos = plt.subplots(5, 3, figsize=(7.2, 10.4), sharex=True, sharey=True)
    for t, ax in zip(tend.index, eixos.flat):
        r = tend.loc[t]
        ax.plot(com.index, com[str(t)], color=AZUL, linewidth=2, label="todos os documentos")
        ax.plot(sem.index, sem[str(t)], color=LARANJA, linewidth=2, linestyle="--",
                label="sem relatórios de estágio")
        m_com = marca(r["p"], r["q_fdr"])
        m_sem = marca(r["p_sem_relatorios"], r["q_fdr_sem_relatorios"])
        ax.set_title(textwrap.fill(f"T{t} {rotulos[t]}", 34), fontsize=7.5, loc="left")
        # Texto da significância no canto: um por série, com o p e o q do Mann-Kendall.
        nota = (f"todos: p={virgula(r['p'], 3)} q={virgula(r['q_fdr'], 3)}{m_com}\n"
                f"sem rel.: p={virgula(r['p_sem_relatorios'], 3)} "
                f"q={virgula(r['q_fdr_sem_relatorios'], 3)}{m_sem}")
        ax.text(0.02, 0.97, nota, transform=ax.transAxes, fontsize=5.5, va="top", color=CINZA)
        if m_com or m_sem:
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color(TEXTO)
                ax.spines[lado].set_linewidth(1.4)
    # Espaço livre no topo de cada painel para a nota do p e do q não tapar as linhas.
    topo = max(com.max().max(), sem.max().max())
    eixos.flat[0].set_ylim(0, topo * 1.45)
    for ax in eixos[:, 0]:
        ax.set_ylabel("% dos resumos")
        ax.yaxis.set_major_formatter(eixo_virgula("y", 0))
    for ax in eixos[-1, :]:
        ax.set_xticks([2012, 2015, 2018, 2021, 2025])
    eixos.flat[1].legend(loc="lower left", fontsize=6)
    fig.suptitle("Proporção de cada tópico por ano (dev). Mann-Kendall: * p < 0,05 sem correção; "
                 "** q < 0,05 com FDR", fontsize=8.5)
    fig.tight_layout()
    guardar(fig, "tendencias_topicos")


# --- 4. Escolha do k ---------------------------------------------------------------------------------

def figura_selecao_k():
    """Desenha a coerência (C_V e NPMI) e a silhueta para cada k, no LDA e no BERTopic, com o k escolhido
    marcado. Chamada pelo main(); os números vêm do selecao_k.csv."""
    s = pd.read_csv(TOPICOS / "selecao_k.csv")
    k_escolhido = yaml.safe_load(open("config.yaml", encoding="utf-8"))["topicos"]["escolha"]["k"]
    metricas = [("c_v", "Coerência C_V", 2), ("c_npmi", "Coerência NPMI", 3), ("silhueta", "Silhueta", 3)]
    cores = {"BERTopic (UMAP + KMeans)": AZUL, "LDA": LARANJA}

    fig, eixos = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (col, titulo, casas) in zip(eixos, metricas):
        for modelo, cor in cores.items():
            d = s[(s["modelo"] == modelo) & s[col].notna()]
            if len(d):
                ax.plot(d["k"], d[col], marker="o", markersize=4, color=cor, linewidth=2, label=modelo)
        ax.axvline(k_escolhido, color=CINZA, linestyle="--", linewidth=1)
        ax.set_title(titulo)
        ax.set_xlabel("k (nº de tópicos)")
        ax.set_xticks(sorted(s["k"].unique()))
        ax.yaxis.set_major_formatter(eixo_virgula("y", casas))
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.08))
    eixos[2].text(0.98, 0.97, "silhueta só no BERTopic", transform=eixos[2].transAxes,
                  ha="right", va="top", fontsize=6.5, color=CINZA)
    fig.suptitle(f"Escolha do número de tópicos (dev); tracejado: k = {k_escolhido}", fontsize=9)
    fig.tight_layout()
    guardar(fig, "selecao_k")


def main():
    """Ponto de entrada (python -m src.apresentacao.figuras): desenha as 4 figuras do artigo só a partir de
    results/ (nunca do corpus nem do teste) e grava-as em results/figuras/."""
    print("Figuras ->", SAIDA)
    figura_confusao()
    figura_f1_por_escola()
    figura_tendencias()
    figura_selecao_k()


if __name__ == "__main__":
    main()
