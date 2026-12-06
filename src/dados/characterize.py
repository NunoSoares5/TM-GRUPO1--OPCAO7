"""Caracterização do corpus (fase F2, parte 2 do PLANO.md) -> results/caracterizacao/.

As estatísticas agregadas usam o corpus selecionado todo, para a secção Dados do artigo. Os exemplos
para leitura humana vêm só do desenvolvimento e ficam em data/interim/, fora do git,
porque são excertos dos resumos.

Uso (a partir da raiz do repositório):
    python -m src.dados.characterize
"""
import collections
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.dados.build_corpus import select, selection_steps  # noqa: E402
from src.dados.split import load_dev  # noqa: E402

OUT = Path("results/caracterizacao")
EXEMPLOS = Path("data/interim/exemplos_caracterizacao.md")

# Grafias anteriores ao Acordo Ortográfico de 1990, frequentes em texto académico; todas mudaram.
PRE_AO90 = ["objectivo", "objectivos", "projecto", "projectos", "direcção", "acção", "acções", "actual",
            "actualmente", "actividade", "actividades", "efectivo", "efectiva", "colectivo", "colectiva",
            "selecção", "protecção", "eléctrico", "eléctrica", "arquitectura", "óptimo", "óptima",
            "adopção", "respectivo", "respectiva", "respectivamente"]
RE_PRE_AO90 = re.compile(r"\b(?:" + "|".join(PRE_AO90) + r")\b", re.I)
# Variante do português (heurística). Só marcadores que não dependem do Acordo Ortográfico: as
# consoantes mudas ('objectivo') são da grafia antiga do PT-PT, não do PT-BR. São o acento agudo
# (PT-PT) ou circunflexo (PT-BR) antes de m/n, vocabulário e o progressivo ('está a fazer' / 'está
# fazendo'). Há gralhas e autores que misturam ('gênero' num texto com 'controlo'), por isso
# reportam-se duas regras (variante_do_resumo): a maioria simples e uma margem de >= 2 marcadores. A
# verdade fica entre as duas (verificado à mão em amostras do dev, 22 nov).
MARCADORES = {
    "PT-PT": [r"económic\w*", r"académic\w*", r"fenómenos?", r"géneros?", r"prémios?", r"anónim\w*",
              r"autónom\w*", r"e(?:c)?letrónic\w*", r"quilómetros?", r"génese",
              r"registos?", r"utilizador\w*", r"equipas?", r"factos?", r"contactos?", r"ecrãs?",
              r"telemóve(?:l|is)", r"secç(?:ão|ões)", r"controlos?", r"aced(?:er|e|em|ido|ida|idos|idas|eram|endo)",
              r"(?:está|estão|estava|estavam|estar|esteve|estiveram|estamos)\s+a\s+\w+(?:ar|er|ir)"],
    "PT-BR": [r"econômic\w*", r"acadêmic\w*", r"fenômenos?", r"gêneros?", r"prêmios?", r"anônim\w*",
              r"autônom\w*", r"eletrônic\w*", r"quilômetros?", r"gênese",
              r"registros?", r"usuári[oa]s?", r"equipes?", r"fatos?", r"contatos?", r"seç(?:ão|ões)",
              r"(?:está|estão|estava|estavam|estar|esteve|estiveram|estamos|vem|vêm|vinha)\s+(?!quando\b)\w+(?:ando|endo|indo)"],
}
RE_VARIANTE = {v: re.compile(r"\b(?:" + "|".join(m) + r")\b", re.I) for v, m in MARCADORES.items()}
RE_MOJIBAKE = re.compile(r"Ã[\x80-\xbf]|â€")   # UTF-8 lido como Latin-1 ('Ã©' em vez de 'é')
RE_HIFEN = re.compile(r"\w- \w")              # 'apren- dizagem' (quebra do PDF), mas também 'pré- e pós-'
TOKEN = re.compile(r"[^\W\d_]+")

# Cores (skill dataviz): série em azul, texto e eixos em tons neutros; fundo branco do artigo.
BLUE, INK, INK2, MUTED, GRID, BASE = "#2a78d6", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK2, "text.color": INK, "axes.edgecolor": BASE,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
                     "ytick.labelcolor": INK2, "savefig.facecolor": "white"})


def _axes():
    """Cria uma figura pequena com o estilo do artigo (sem as margens de cima e da direita, grelha horizontal).
    Usada pelo by_year, pelo zipf e pelo orthography; o tamanho cabe na largura de texto do LNCS."""
    fig, ax = plt.subplots(figsize=(4.8, 2.4))  # cabe na largura de texto do LNCS (12,2 cm)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, name):
    """Grava uma figura em PDF e em PNG em results/caracterizacao/ e fecha-a.
    Usada pelo by_year, pelo zipf e pelo orthography."""
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def funnel(df, cfg):
    """Conta os documentos que ficam depois de cada filtro do funil e grava o funil.csv.
    Chamada pelo main(); usa o mesmo selection_steps do build_corpus, por isso é o funil dos filtros usados."""
    mask, rows = pd.Series(True, index=df.index), [("registos recolhidos", len(df))]
    for name, cond in selection_steps(df, cfg):
        mask &= cond
        rows.append((name, int(mask.sum())))
    out = pd.DataFrame(rows, columns=["passo", "documentos"])
    out.to_csv(OUT / "funil.csv", index=False)
    return out


def tables(sel):
    """Grava três tabelas do corpus selecionado: escolas × tipo, licenças e comprimento dos resumos por escola.
    Chamada pelo main(); mostram o desequilíbrio das classes e as licenças em falta."""
    escolas = pd.crosstab(sel["escola"], sel["tipo"], margins=True, margins_name="total")
    escolas["% do total"] = (100 * escolas["total"] / len(sel)).round(1)
    escolas.sort_values("total", ascending=False).to_csv(OUT / "escolas.csv")

    # 'http(s)://creativecommons.org/licenses/by-nc-nd/4.0/' -> 'CC BY-NC-ND 4.0'; 'N/A' = não indicada
    lic = (sel["licenca"].replace("N/A", None).fillna("não indicada")
           .str.replace(r"^https?://creativecommons\.org/licenses/([^/]+)/([\d.]+)/?$",
                        lambda m: f"CC {m[1].upper()} {m[2]}", regex=True))
    lic = lic.value_counts().rename("documentos").to_frame()
    lic["%"] = (100 * lic["documentos"] / len(sel)).round(1)
    lic.to_csv(OUT / "licencas.csv")

    comp = sel.groupby("escola")["n_palavras"].describe(percentiles=[0.05, 0.5, 0.95]).round(0)
    comp.sort_values("count", ascending=False).to_csv(OUT / "comprimento_por_escola.csv")
    return escolas, lic


def by_year(sel):
    """Conta os documentos por ano e por tipo e grava o docs_por_ano.csv e o gráfico de barras (Fig. 1 do artigo).
    Chamada pelo main()."""
    anos = pd.crosstab(sel["ano"], sel["tipo"])  # sem margins: a linha 'total' tornava o índice texto
    anos["total"] = anos.sum(axis=1)
    anos.to_csv(OUT / "docs_por_ano.csv")
    fig, ax = _axes()
    ax.bar(anos.index, anos["total"], width=0.7, color=BLUE)
    top = anos["total"].idxmax()
    ax.annotate(f"{anos.loc[top, 'total']}", (top, anos.loc[top, "total"]),
                xytext=(0, 3), textcoords="offset points", ha="center", color=INK2)
    ax.set_xticks(anos.index[::2])
    ax.set_xlabel("Ano")
    ax.set_ylabel("Documentos")
    _save(fig, "docs_por_ano")
    return anos


def zipf(sel):
    """Verifica a lei de Zipf: conta as palavras, ajusta uma reta em log-log (só onde a frequência é >= 5) e
    grava o zipf.json (declive, R², hapax, 20 palavras mais frequentes) e a figura. Chamada pelo main()."""
    counts = collections.Counter(t for text in sel["resumo_pt"] for t in TOKEN.findall(text.lower()))
    freq = np.array(sorted(counts.values(), reverse=True))
    ranks = np.arange(1, len(freq) + 1)
    # Ajuste só onde f >= 5: na cauda a frequência fica em degraus (muitos termos empatados) e enviesa o declive.
    fit = freq >= 5
    slope, intercept = np.polyfit(np.log10(ranks[fit]), np.log10(freq[fit]), 1)
    pred = intercept + slope * np.log10(ranks[fit])
    r2 = 1 - np.sum((np.log10(freq[fit]) - pred) ** 2) / np.sum((np.log10(freq[fit]) - np.log10(freq[fit]).mean()) ** 2)
    info = {"tokens": int(freq.sum()), "vocabulario": len(freq), "hapax": int((freq == 1).sum()),
            "hapax_%_vocabulario": round(100 * (freq == 1).mean(), 1), "declive": round(slope, 3),
            "intercepto_log10": round(intercept, 3), "r2": round(r2, 4),
            "intervalo_ajuste": f"ranks 1–{int(fit.sum())} (f >= 5)",
            "top20": [w for w, _ in counts.most_common(20)]}
    (OUT / "zipf.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fig, ax = _axes()
    ax.loglog(ranks, freq, color=BLUE, linewidth=1.5, label="Observado")
    ax.loglog(ranks, freq[0] / ranks, color=MUTED, linewidth=1, linestyle=(0, (4, 2)),
              label="Zipf ideal ($f_1/r$)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Posição (rank)")
    ax.set_ylabel("Frequência")
    ax.legend(frameon=False, labelcolor=INK2)
    # vírgula decimal, como no artigo
    rotulo = f"declive ajustado {slope:.2f} (R² {r2:.3f})".replace(".", ",")
    ax.text(0.98, 0.95, rotulo, transform=ax.transAxes, ha="right", va="top", color=INK2)
    _save(fig, "zipf")
    return info


def orthography(sel):
    """Mede, por ano, a percentagem de resumos com grafia anterior ao AO90 ('objectivo', 'acção'…) e grava
    a tabela e a figura. Chamada pelo main(); justifica a normalização AO90 do pré-processamento."""
    pre = sel["resumo_pt"].str.contains(RE_PRE_AO90)
    out = (100 * pre.groupby(sel["ano"]).mean()).round(1).rename("% resumos com grafia pré-AO90").to_frame()
    out.to_csv(OUT / "ortografia_ao90.csv")
    s = out.iloc[:, 0]
    fig, ax = _axes()
    ax.plot(s.index, s.values, color=BLUE, linewidth=1.5, marker="o", markersize=4,
            markeredgecolor="white", markeredgewidth=1)
    for year in (s.index[0], s.index[-1]):
        ax.annotate(f"{s[year]:.0f}%", (year, s[year]), xytext=(0, 5), textcoords="offset points",
                    ha="center", color=INK2)
    ax.set_ylim(0, s.max() * 1.25)
    ax.set_xticks(s.index[::2])
    ax.set_xlabel("Ano")
    ax.set_ylabel("% de resumos")
    _save(fig, "ortografia_ao90")
    return s


def noise(df, sel):
    """Conta o ruído do corpus (mojibake, possíveis hífenes partidos, resumos muito longos, registos sem resumo
    em português ou só em inglês, menções removidas) e grava o ruido.json. Chamada pelo main()."""
    t = sel["resumo_pt"]
    info = {
        "resumos_com_mojibake": int(t.str.contains(RE_MOJIBAKE).sum()),
        "resumos_com_hifen_partido_possivel": int(t.str.contains(RE_HIFEN).sum()),
        "resumos_com_mais_de_1000_palavras": int((sel["n_palavras"] > 1000).sum()),
        "registos_sem_resumo_pt": int(df["resumo_pt"].isna().sum()),
        "registos_so_com_resumo_en": int((df["linguas_resumos"] == "en").sum()),
        "registos_com_resumo_em_3_ou_mais_linguas": int((df["linguas_resumos"].str.count(",") >= 2).sum()),
        "documentos_selecionados_com_mencoes_removidas": int((sel["n_mencoes_removidas"] > 0).sum()),
    }
    (OUT / "ruido.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def variante_do_resumo(texto, margem=1):
    """Classifica um resumo como 'PT-PT', 'PT-BR' ou 'indeterminado': ganha a variante com pelo menos
    `margem` marcadores a mais do que a outra (MARCADORES). Usada pelo variant e pelo dev_examples."""
    d = len(RE_VARIANTE["PT-BR"].findall(texto)) - len(RE_VARIANTE["PT-PT"].findall(texto))
    return "PT-BR" if d >= margem else "PT-PT" if d <= -margem else "indeterminado"


def variant(sel):
    """Estima a proporção de resumos em PT-BR com as duas regras (maioria simples e margem de 2 marcadores),
    no total, por escola e por tipo, e grava o variante.csv e o variante.json. Chamada pelo main()."""
    info = {"metodo": "marcadores lexicais e ortográficos que não dependem do AO90 (src/dados/characterize.py, "
                      "MARCADORES). 'maioria' = a variante com mais marcadores; 'margem_2' = só com pelo menos "
                      "2 marcadores a mais. A proporção real fica entre as duas.",
            "documentos": int(len(sel))}
    tab = pd.DataFrame({"documentos": sel["escola"].value_counts()})
    for nome, margem in [("maioria", 1), ("margem_2", 2)]:
        v = sel["resumo_pt"].map(lambda t: variante_do_resumo(t, margem))
        info[nome] = {"%": {k: round(100 * n / len(v), 1) for k, n in v.value_counts().items()},
                      "%_PT-BR_por_tipo": (100 * (v == "PT-BR").groupby(sel["tipo"]).mean()).round(1).to_dict()}
        tab[f"% PT-BR ({nome})"] = (100 * (v == "PT-BR").groupby(sel["escola"]).mean()).round(1)
    tab.loc["total"] = [len(sel)] + [info[n]["%"].get("PT-BR", 0.0) for n in ("maioria", "margem_2")]
    tab["documentos"] = tab["documentos"].astype(int)
    tab.to_csv(OUT / "variante.csv")
    (OUT / "variante.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def duplicates(sel):
    """Conta os grupos de quase-duplicados do corpus selecionado (coluna grupo_dup do build_corpus) e grava o
    duplicados.json. Chamada pelo main()."""
    tam = sel["grupo_dup"].value_counts()
    grandes = tam[tam > 1]
    info = {"documentos": int(len(sel)), "grupos": int(len(tam)),
            "grupos_com_mais_de_um_documento": int(len(grandes)),
            "documentos_nesses_grupos": int(grandes.sum()),
            "maior_grupo": int(tam.max()),
            "tamanhos": {int(k): int(n) for k, n in grandes.value_counts().sort_index().items()}}
    (OUT / "duplicados.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def dev_examples():
    """Escreve excertos de resumos do dev para leitura humana (relatórios de estágio, ruído, variante PT-BR)
    em data/interim/, fora do git. Chamada pelo main(); usa só o load_dev(), nunca o teste."""
    dev = load_dev()
    t = dev["resumo_pt"]

    def snippet(text, pattern, width=140):
        """Devolve o pedaço do texto à volta da primeira ocorrência do padrão (ou o início, se não houver).
        Usada só dentro do dev_examples."""
        m = re.search(pattern, text)
        return text[max(0, m.start() - width):m.end() + width] if m else text[:2 * width]

    blocks = []
    rel = t.str.contains(r"relatório de estágio", case=False)
    est = t.str.contains(r"estágio", case=False)
    blocks.append((f"'relatório de estágio' no resumo, sem marca de relatório ({rel.sum()} no dev)",
                   [snippet(x, r"(?i)relatório de estágio") for x in t[rel].head(8)]))
    blocks.append((f"'estágio' noutras teses ({(est & ~rel).sum()} no dev)",
                   [snippet(x, r"(?i)estágio") for x in t[est & ~rel].head(5)]))
    for title, pattern in [("mojibake", RE_MOJIBAKE), ("hífen partido possível", RE_HIFEN)]:
        hits = t[t.str.contains(pattern)]
        blocks.append((f"{title} ({len(hits)} no dev)", [snippet(x, pattern, 60) for x in hits.head(5)]))
    # Para verificar a heurística da variante: os resumos classificados como PT-BR, com o marcador.
    br = t[t.map(variante_do_resumo) == "PT-BR"]
    blocks.append((f"variante PT-BR pela maioria simples ({len(br)} no dev); verificar se são mesmo PT-BR",
                   [snippet(x, RE_VARIANTE["PT-BR"], 80) for x in br.sample(min(10, len(br)), random_state=0)]))

    EXEMPLOS.parent.mkdir(parents=True, exist_ok=True)
    with EXEMPLOS.open("w", encoding="utf-8") as f:
        for title, items in blocks:
            f.write(f"## {title}\n\n" + "".join(f"- …{x}…\n" for x in items) + "\n")
    return [(title, len(items)) for title, items in blocks], rel.sum()


def main():
    """Ponto de entrada (python -m src.dados.characterize): carrega o corpus, aplica o funil e chama as funções
    de caracterização; cada uma grava os seus ficheiros em results/caracterizacao/."""
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(cfg["corpus"]["output"])
    sel = select(df, cfg, verbose=False)

    print(funnel(df, cfg).to_string(index=False))
    escolas, lic = tables(sel)
    print(f"\n{escolas.sort_values('total', ascending=False).to_string()}\n\n{lic.to_string()}")
    anos = by_year(sel)
    print(f"\ndocumentos por ano: {anos['total'].to_dict()}")
    z = zipf(sel)
    print(f"\nZipf: {json.dumps({k: v for k, v in z.items() if k != 'top20'}, ensure_ascii=False)}")
    print(f"top 20: {' '.join(z['top20'])}")
    print(f"\n% resumos com grafia pré-AO90 por ano: {orthography(sel).to_dict()}")
    print(f"\nruído: {json.dumps(noise(df, sel), ensure_ascii=False, indent=1)}")
    print(f"\nvariante: {json.dumps(variant(sel), ensure_ascii=False, indent=1)}")
    print(f"\nduplicados: {json.dumps(duplicates(sel), ensure_ascii=False, indent=1)}")
    blocks, n_rel = dev_examples()
    print(f"\nexemplos do dev em {EXEMPLOS}: {blocks}")
    print(f"figuras e tabelas em {OUT}/")


if __name__ == "__main__":
    main()
